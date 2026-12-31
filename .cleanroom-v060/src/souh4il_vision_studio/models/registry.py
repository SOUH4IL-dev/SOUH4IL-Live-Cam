"""Safe, atomic local metadata registry for Vision-Studio models."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from .license import ModelLicenseMetadata
from .manifest import MANIFEST_SCHEMA_VERSION, ModelManifest

REGISTRY_SCHEMA_VERSION = 1
_PROTECTED_PATH_MARKERS = ("original_models", "model_backup_manifest_sha256")


class RegistryError(Exception):
    """Base error for model registry operations."""


class RegistryCorruptionError(RegistryError):
    """Raised when registry JSON or records are malformed."""


class UnsupportedSchemaError(RegistryError):
    """Raised when registry schema version is newer or unsupported."""


class DuplicateModelError(RegistryError):
    """Raised on conflicting model_id with a different SHA-256."""


@dataclass(frozen=True, slots=True)
class RegisterResult:
    manifest: ModelManifest
    status: str  # "registered" | "duplicate_content"


class ModelRegistry:
    """Versioned, atomic JSON registry strictly separated from model backups."""

    def __init__(self, path: Path) -> None:
        normalized = str(path).lower().replace("/", "\\")
        if any(marker in normalized for marker in _PROTECTED_PATH_MARKERS):
            raise RegistryError(
                "Refusing to place mutable registry inside immutable ORIGINAL_MODELS backup"
            )
        self._path = path
        self._models: dict[str, ModelManifest] = {}
        self._extra: dict[str, Any] = {}

    @classmethod
    def for_current_user(cls) -> "ModelRegistry":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return cls(base / "SOUH4IL DEV" / "Vision Studio" / "models-registry.json")

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> None:
        """Load registry metadata without silently overwriting corrupt files."""
        if not self._path.exists():
            self._models = {}
            self._extra = {}
            return
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RegistryCorruptionError(
                f"Model registry could not be read: {type(error).__name__}"
            ) from error
        if not isinstance(payload, dict):
            raise RegistryCorruptionError("Model registry root must be a JSON object")

        version = payload.get("schema_version")
        if version == 0:
            raise UnsupportedSchemaError(
                "Registry schema v0 detected; run migrate_if_needed() explicitly"
            )
        if version != REGISTRY_SCHEMA_VERSION:
            raise UnsupportedSchemaError(f"Unsupported registry schema version: {version!r}")

        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise RegistryCorruptionError("Model registry 'models' field must be a list")

        loaded: dict[str, ModelManifest] = {}
        for index, raw_entry in enumerate(raw_models):
            try:
                manifest = ModelManifest.from_dict(raw_entry)
            except ValueError as error:
                raise RegistryCorruptionError(
                    f"Invalid model manifest at index {index}: {error}"
                ) from error
            if manifest.model_id in loaded:
                raise RegistryCorruptionError(
                    f"Duplicate model_id in registry: {manifest.model_id}"
                )
            loaded[manifest.model_id] = manifest

        self._models = loaded
        self._extra = {
            k: v for k, v in payload.items() if k not in {"schema_version", "models"}
        }

    def save(self) -> None:
        """Atomically persist registry JSON via temp file + os.replace."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = dict(self._extra)
        payload["schema_version"] = REGISTRY_SCHEMA_VERSION
        payload["models"] = [
            self._models[mid].to_dict() for mid in sorted(self._models.keys())
        ]
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(json.dumps(payload, indent=2, sort_keys=True))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._path)
            temporary = None
            _fsync_parent_dir_best_effort(self._path.parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def migrate_if_needed(self) -> bool:
        """Idempotently migrate a v0 registry file to v1 with a .bak backup.

        Returns True if a migration occurred, False if already v1 or absent.
        """
        if not self._path.exists():
            self._models = {}
            self._extra = {}
            return False

        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RegistryCorruptionError(
                f"Cannot migrate unreadable registry: {type(error).__name__}"
            ) from error
        if not isinstance(payload, dict):
            raise RegistryCorruptionError("Cannot migrate non-object registry JSON")

        version = payload.get("schema_version")
        if version == REGISTRY_SCHEMA_VERSION:
            self.load()
            return False
        if version != 0:
            raise UnsupportedSchemaError(f"Unsupported registry schema version: {version!r}")

        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise RegistryCorruptionError("Legacy registry 'models' field must be a list")

        migrated: dict[str, ModelManifest] = {}
        for index, raw_entry in enumerate(raw_models):
            if not isinstance(raw_entry, dict):
                raise RegistryCorruptionError(f"Legacy entry at index {index} is not an object")
            upgraded = dict(raw_entry)
            upgraded.setdefault("schema_version", MANIFEST_SCHEMA_VERSION)
            upgraded.setdefault("task", "unknown")
            upgraded.setdefault("source", "user_imported")
            try:
                manifest = ModelManifest.from_dict(upgraded)
            except ValueError as error:
                raise RegistryCorruptionError(
                    f"Legacy entry at index {index} failed validation: {error}"
                ) from error
            migrated[manifest.model_id] = manifest

        backup_path = self._path.with_suffix(self._path.suffix + ".bak")
        shutil.copy2(self._path, backup_path)

        self._models = migrated
        self._extra = {
            k: v for k, v in payload.items() if k not in {"schema_version", "models"}
        }
        self.save()
        return True

    def register(self, manifest: ModelManifest) -> RegisterResult:
        """Register a validated manifest enforcing explicit duplicate rules."""
        if not isinstance(manifest, ModelManifest):
            raise RegistryError("manifest must be a ModelManifest instance")

        existing_by_id = self._models.get(manifest.model_id)
        if existing_by_id is not None:
            if existing_by_id.sha256 == manifest.sha256:
                return RegisterResult(manifest=existing_by_id, status="duplicate_content")
            raise DuplicateModelError(
                f"model_id '{manifest.model_id}' already registered with a different SHA-256"
            )

        for existing in self._models.values():
            if existing.sha256 == manifest.sha256:
                return RegisterResult(manifest=existing, status="duplicate_content")

        self._models[manifest.model_id] = manifest
        return RegisterResult(manifest=manifest, status="registered")

    def get(self, model_id: str) -> ModelManifest | None:
        return self._models.get(model_id)

    def list_models(self) -> list[ModelManifest]:
        return [self._models[mid] for mid in sorted(self._models.keys())]

    def update_metadata(
        self,
        model_id: str,
        *,
        display_name: str | None = None,
        enabled: bool | None = None,
        license_metadata: ModelLicenseMetadata | None = None,
        compatibility_notes: str | None = None,
    ) -> ModelManifest:
        """Update only mutable descriptive metadata; identity and hashes stay immutable."""
        existing = self._models.get(model_id)
        if existing is None:
            raise KeyError(f"Unknown model_id: {model_id}")
        updated = replace(
            existing,
            display_name=existing.display_name if display_name is None else display_name,
            enabled=existing.enabled if enabled is None else enabled,
            license=existing.license if license_metadata is None else license_metadata,
            compatibility_notes=(
                existing.compatibility_notes
                if compatibility_notes is None
                else compatibility_notes
            ),
        )
        self._models[model_id] = updated
        return updated

    def remove_entry(self, model_id: str) -> ModelManifest | None:
        """Remove a registry entry only. Never deletes files on disk or backups."""
        return self._models.pop(model_id, None)


def _fsync_parent_dir_best_effort(directory: Path) -> None:
    """Sync parent directory metadata on POSIX; Windows does not support dir fsync via os.open."""
    if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        return
