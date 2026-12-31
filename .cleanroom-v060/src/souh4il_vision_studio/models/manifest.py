"""Versioned, strictly validated model manifest schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Any

from .license import ModelLicenseMetadata

MANIFEST_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,127}$")


class ModelTask(str, Enum):
    FACE_SWAP = "face_swap"
    FACE_ENHANCE = "face_enhance"
    FACE_RESTORE = "face_restore"
    UNKNOWN = "unknown"


class ModelSource(str, Enum):
    ORIGINAL_PRESERVED = "original_preserved"
    USER_IMPORTED = "user_imported"
    APP_MANAGED = "app_managed"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Declarative ONNX tensor metadata without executing the model."""

    name: str
    shape: tuple[int | str, ...]
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TensorSpec.name must be a non-empty string")
        if not isinstance(self.shape, tuple) or not self.shape:
            raise ValueError("TensorSpec.shape must be a non-empty tuple")
        for dim in self.shape:
            if isinstance(dim, bool) or not isinstance(dim, (int, str)):
                raise ValueError(f"Invalid tensor dimension: {dim!r}")
            if isinstance(dim, int) and dim <= 0:
                raise ValueError(f"Tensor dimension must be positive: {dim}")
            if isinstance(dim, str) and not dim.strip():
                raise ValueError("Symbolic tensor dimension must be non-empty")
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError("TensorSpec.dtype must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TensorSpec":
        if not isinstance(data, dict):
            raise ValueError("TensorSpec entry must be a mapping")
        raw_shape = data.get("shape")
        if not isinstance(raw_shape, list) or not raw_shape:
            raise ValueError("TensorSpec.shape must be a non-empty list")
        return cls(
            name=data.get("name", ""),
            shape=tuple(raw_shape),
            dtype=data.get("dtype", "float32"),
        )


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Validated metadata describing a registered model artifact."""

    model_id: str
    display_name: str
    task: ModelTask
    filename: str
    sha256: str
    file_size: int
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[TensorSpec, ...] = ()
    opset_version: int | None = None
    precision: str | None = None
    required_providers: tuple[str, ...] = ("CPUExecutionProvider",)
    compatibility_notes: str | None = None
    source: ModelSource = ModelSource.USER_IMPORTED
    license: ModelLicenseMetadata = field(default_factory=ModelLicenseMetadata.unknown)
    enabled: bool = True
    registered_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    schema_version: int = MANIFEST_SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported manifest schema version: {self.schema_version}")
        if not isinstance(self.model_id, str) or not _MODEL_ID_RE.match(self.model_id):
            raise ValueError(f"Invalid model_id: {self.model_id!r}")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("display_name must be a non-empty string")
        if not isinstance(self.task, ModelTask):
            raise ValueError(f"Invalid task: {self.task!r}")
        _validate_basename(self.filename)
        normalized_sha = self.sha256.lower() if isinstance(self.sha256, str) else ""
        if not _SHA256_RE.match(normalized_sha):
            raise ValueError(f"Invalid SHA-256 digest: {self.sha256!r}")
        object.__setattr__(self, "sha256", normalized_sha)
        if isinstance(self.file_size, bool) or not isinstance(self.file_size, int) or self.file_size < 0:
            raise ValueError(f"file_size must be a non-negative integer: {self.file_size!r}")
        if not isinstance(self.source, ModelSource):
            raise ValueError(f"Invalid source: {self.source!r}")
        if self.opset_version is not None and (
            isinstance(self.opset_version, bool)
            or not isinstance(self.opset_version, int)
            or self.opset_version <= 0
        ):
            raise ValueError(f"opset_version must be a positive integer: {self.opset_version!r}")
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        if not isinstance(self.license, ModelLicenseMetadata):
            raise ValueError("license must be a ModelLicenseMetadata instance")
        if not isinstance(self.inputs, tuple) or not all(
            isinstance(item, TensorSpec) for item in self.inputs
        ):
            raise ValueError("inputs must be a tuple of TensorSpec")
        if not isinstance(self.outputs, tuple) or not all(
            isinstance(item, TensorSpec) for item in self.outputs
        ):
            raise ValueError("outputs must be a tuple of TensorSpec")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = dict(self.extra)
        payload.update(
            {
                "schema_version": self.schema_version,
                "model_id": self.model_id,
                "display_name": self.display_name,
                "task": self.task.value,
                "filename": self.filename,
                "sha256": self.sha256,
                "file_size": self.file_size,
                "inputs": [spec.to_dict() for spec in self.inputs],
                "outputs": [spec.to_dict() for spec in self.outputs],
                "opset_version": self.opset_version,
                "precision": self.precision,
                "required_providers": list(self.required_providers),
                "compatibility_notes": self.compatibility_notes,
                "source": self.source.value,
                "license": self.license.to_dict(),
                "enabled": self.enabled,
                "registered_at": self.registered_at,
            }
        )
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelManifest":
        if not isinstance(data, dict):
            raise ValueError("ModelManifest payload must be a mapping")
        schema_version = data.get("schema_version")
        if schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported manifest schema version: {schema_version!r}")
        known_keys = {
            "schema_version",
            "model_id",
            "display_name",
            "task",
            "filename",
            "sha256",
            "file_size",
            "inputs",
            "outputs",
            "opset_version",
            "precision",
            "required_providers",
            "compatibility_notes",
            "source",
            "license",
            "enabled",
            "registered_at",
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}
        raw_inputs = data.get("inputs", [])
        raw_outputs = data.get("outputs", [])
        raw_providers = data.get("required_providers", ["CPUExecutionProvider"])
        if not isinstance(raw_inputs, list) or not isinstance(raw_outputs, list):
            raise ValueError("inputs and outputs must be lists")
        if not isinstance(raw_providers, list) or not all(
            isinstance(item, str) for item in raw_providers
        ):
            raise ValueError("required_providers must be a list of strings")
        return cls(
            model_id=data.get("model_id", ""),
            display_name=data.get("display_name", ""),
            task=ModelTask(data.get("task", ModelTask.UNKNOWN.value)),
            filename=data.get("filename", ""),
            sha256=data.get("sha256", ""),
            file_size=data.get("file_size"),  # type: ignore[arg-type]
            inputs=tuple(TensorSpec.from_dict(item) for item in raw_inputs),
            outputs=tuple(TensorSpec.from_dict(item) for item in raw_outputs),
            opset_version=data.get("opset_version"),
            precision=data.get("precision"),
            required_providers=tuple(raw_providers),
            compatibility_notes=data.get("compatibility_notes"),
            source=ModelSource(data.get("source", ModelSource.USER_IMPORTED.value)),
            license=ModelLicenseMetadata.from_dict(data.get("license")),
            enabled=data.get("enabled", True),
            registered_at=data.get("registered_at", ""),
            schema_version=schema_version,
            extra=extra,
        )


def _validate_basename(filename: Any) -> None:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"filename must be a non-empty basename: {filename!r}")
    if filename in {".", ".."}:
        raise ValueError(f"filename must not be '.' or '..': {filename!r}")
    if "/" in filename or "\\" in filename or ":" in filename or "\x00" in filename:
        raise ValueError(f"filename must not contain path separators, drives, or NUL: {filename!r}")
    win_path = PureWindowsPath(filename)
    posix_path = PurePosixPath(filename)
    if win_path.is_absolute() or posix_path.is_absolute() or win_path.drive or win_path.root:
        raise ValueError(f"filename must not be an absolute, drive, or UNC path: {filename!r}")
    if win_path.name != filename or posix_path.name != filename:
        raise ValueError(f"filename must be a plain basename: {filename!r}")
