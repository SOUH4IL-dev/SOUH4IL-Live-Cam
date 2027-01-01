"""Safe, atomic model importer into application-managed storage (Phase F3.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import os
from pathlib import Path
import tempfile
import time

from .compatibility import CompatibilityReport, ModelCompatibilityAnalyzer
from .license import ModelLicenseMetadata
from .manifest import ModelManifest, ModelSource, _validate_basename
from .registry import DuplicateModelError, ModelRegistry
from .validator import ModelValidator, ValidationReport

_COPY_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_PROTECTED_PATH_MARKERS = ("original_models", "model_backup_manifest_sha256")


class ImportErrorCode(str, Enum):
    PROTECTED_DESTINATION = "PROTECTED_DESTINATION"
    INVALID_FILENAME = "INVALID_FILENAME"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    EXISTING_FILE_COLLISION = "EXISTING_FILE_COLLISION"
    DUPLICATE_MODEL = "DUPLICATE_MODEL"
    COPY_FAILED = "COPY_FAILED"
    HASH_MISMATCH = "HASH_MISMATCH"
    REGISTRY_FAILED = "REGISTRY_FAILED"


class ModelImportError(Exception):
    """Structured error raised when a model import cannot complete safely."""

    def __init__(self, code: ImportErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ImportRequest:
    source_path: Path
    model_id: str
    display_name: str
    license_metadata: ModelLicenseMetadata | None = None
    target_filename: str | None = None


@dataclass(frozen=True, slots=True)
class ImportResult:
    manifest: ModelManifest
    destination_path: Path
    validation: ValidationReport
    compatibility: CompatibilityReport


class ModelImporter:
    """Copies validated ONNX models into app-managed storage with SHA-256 verification.

    Single-instance policy:
        Vision-Studio is designed as a single-process desktop application. The
        cooperative lockfile (``.<filename>.lock``) prevents accidental same-name
        races and allows safe stale-lock recovery after a crash, but does not
        replace OS-level coordination against unrelated external writers.
    """

    def __init__(
        self,
        managed_dir: Path,
        registry: ModelRegistry,
        validator: ModelValidator | None = None,
        compatibility: ModelCompatibilityAnalyzer | None = None,
        allowed_root: Path | None = None,
        stale_lock_seconds: float = 3600.0,
    ) -> None:
        raw_norm = str(managed_dir).lower().replace("/", "\\")
        try:
            resolved_dir = managed_dir.resolve()
        except OSError as error:
            raise ModelImportError(
                ImportErrorCode.PROTECTED_DESTINATION,
                f"Unable to resolve managed storage path: {type(error).__name__}",
            ) from error
        resolved_norm = str(resolved_dir).lower().replace("/", "\\")
        if any(marker in raw_norm or marker in resolved_norm for marker in _PROTECTED_PATH_MARKERS):
            raise ModelImportError(
                ImportErrorCode.PROTECTED_DESTINATION,
                "Refusing to import models into immutable ORIGINAL_MODELS backup",
            )
        if allowed_root is not None:
            resolved_root = allowed_root.resolve()
            try:
                resolved_dir.relative_to(resolved_root)
            except ValueError as error:
                raise ModelImportError(
                    ImportErrorCode.PROTECTED_DESTINATION,
                    "Managed storage path escapes the permitted application storage root",
                ) from error
        self._managed_dir = resolved_dir
        self._registry = registry
        self._validator = validator or ModelValidator()
        self._compatibility = compatibility or ModelCompatibilityAnalyzer()
        self._stale_lock_seconds = max(0.0, stale_lock_seconds)

    def import_model(self, request: ImportRequest) -> ImportResult:
        filename = request.target_filename if request.target_filename is not None else request.source_path.name
        try:
            _validate_basename(filename)
        except ValueError as error:
            raise ModelImportError(ImportErrorCode.INVALID_FILENAME, str(error)) from error

        validation = self._validator.validate(request.source_path)
        if not validation.format_valid or not validation.metadata_valid or validation.sha256 is None:
            detail = "; ".join(validation.errors) or "Model validation failed"
            raise ModelImportError(ImportErrorCode.VALIDATION_FAILED, detail)

        compatibility = self._compatibility.analyze(validation)

        # Enforce duplicate rules before copying large files
        existing_by_id = self._registry.get(request.model_id)
        if existing_by_id is not None:
            raise ModelImportError(
                ImportErrorCode.DUPLICATE_MODEL,
                f"model_id '{request.model_id}' is already registered",
            )
        for existing in self._registry.list_models():
            if existing.sha256 == validation.sha256:
                raise ModelImportError(
                    ImportErrorCode.DUPLICATE_MODEL,
                    f"Model content with identical SHA-256 is already registered as '{existing.model_id}'",
                )

        target_path = self._managed_dir / filename
        if target_path.exists():
            raise ModelImportError(
                ImportErrorCode.EXISTING_FILE_COLLISION,
                f"Destination file already exists: {filename}",
            )

        self._managed_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self._managed_dir / f".{filename}.lock"
        lock_acquired = False
        temp_path: Path | None = None
        created_destination = False
        registered_by_this_import = False
        try:
            lock_acquired = self._acquire_lock(lock_path, filename)

            # Re-check existence under exclusive lock before any copy
            if target_path.exists():
                raise ModelImportError(
                    ImportErrorCode.EXISTING_FILE_COLLISION,
                    f"Destination file already exists: {filename}",
                )

            copied_sha256 = self._copy_to_temp(request.source_path, self._managed_dir)
            temp_path = copied_sha256[0]
            dst_digest = copied_sha256[1]
            if dst_digest != validation.sha256:
                raise ModelImportError(
                    ImportErrorCode.HASH_MISMATCH,
                    "Copied file SHA-256 does not match source SHA-256",
                )

            # Atomic publication under exclusive lock: target_path is invisible until complete
            if target_path.exists():
                raise ModelImportError(
                    ImportErrorCode.EXISTING_FILE_COLLISION,
                    f"Destination file already exists: {filename}",
                )
            os.replace(temp_path, target_path)
            temp_path = None
            created_destination = True

            license_meta = request.license_metadata or ModelLicenseMetadata.unknown(
                notes="Imported without verified license metadata"
            )
            meta = validation.metadata
            manifest = ModelManifest(
                model_id=request.model_id,
                display_name=request.display_name,
                task=compatibility.task,
                filename=filename,
                sha256=validation.sha256,
                file_size=validation.file_size,
                inputs=meta.inputs if meta else (),
                outputs=meta.outputs if meta else (),
                opset_version=meta.opset_version if meta else None,
                compatibility_notes=compatibility.notes,
                source=ModelSource.APP_MANAGED,
                license=license_meta,
            )

            try:
                reg_result = self._registry.register(manifest)
                if reg_result.status != "registered":
                    raise DuplicateModelError(
                        f"Model '{manifest.model_id}' conflicts with existing registry content"
                    )
                registered_by_this_import = True
                self._registry.save()
            except (DuplicateModelError, Exception) as error:
                if registered_by_this_import:
                    self._registry.remove_entry(manifest.model_id)
                raise ModelImportError(
                    ImportErrorCode.REGISTRY_FAILED,
                    f"Registry update failed after copy: {type(error).__name__}: {error}",
                ) from error

            return ImportResult(
                manifest=manifest,
                destination_path=target_path,
                validation=validation,
                compatibility=compatibility,
            )
        except ModelImportError:
            if created_destination and target_path.exists():
                target_path.unlink(missing_ok=True)
            raise
        except OSError as error:
            if created_destination and target_path.exists():
                target_path.unlink(missing_ok=True)
            raise ModelImportError(
                ImportErrorCode.COPY_FAILED,
                f"Failed to copy model file: {type(error).__name__}",
            ) from error
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            if lock_acquired:
                lock_path.unlink(missing_ok=True)

    def _acquire_lock(self, lock_path: Path, filename: str) -> bool:
        """Acquire exclusive lockfile, reclaiming only clearly stale locks."""
        for attempt in range(2):
            try:
                lock_fd = os.open(
                    str(lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
                try:
                    os.write(lock_fd, f"pid={os.getpid()} ts={time.time():.0f}\n".encode("ascii"))
                finally:
                    os.close(lock_fd)
                return True
            except FileExistsError as error:
                if attempt == 0 and self._is_stale_lock(lock_path):
                    try:
                        lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                raise ModelImportError(
                    ImportErrorCode.EXISTING_FILE_COLLISION,
                    f"Destination file is locked by another import: {filename}",
                ) from error

    def _is_stale_lock(self, lock_path: Path) -> bool:
        try:
            age = time.time() - lock_path.stat().st_mtime
            return age > self._stale_lock_seconds
        except OSError:
            return False

    @staticmethod
    def _copy_to_temp(source: Path, dest_dir: Path) -> tuple[Path, str]:
        temp_path: Path | None = None
        hasher = hashlib.sha256()
        try:
            with (
                source.open("rb") as src,
                tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=dest_dir,
                    suffix=".tmp",
                    delete=False,
                ) as dst,
            ):
                temp_path = Path(dst.name)
                while chunk := src.read(_COPY_CHUNK_BYTES):
                    dst.write(chunk)
                    hasher.update(chunk)
                dst.flush()
                os.fsync(dst.fileno())
            return temp_path, hasher.hexdigest()
        except Exception:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise
