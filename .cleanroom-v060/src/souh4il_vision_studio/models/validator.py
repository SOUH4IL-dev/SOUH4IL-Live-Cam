"""Read-only ONNX model validation independent of the UI (Phase F3.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path

from .manifest import TensorSpec

DEFAULT_MAX_MODEL_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB


@dataclass(frozen=True, slots=True)
class OnnxMetadata:
    """Extracted ONNX header and tensor signature metadata."""

    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    opset_version: int | None
    ir_version: int | None
    producer_name: str | None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Structured result distinguishing format validity from metadata validity."""

    format_valid: bool
    metadata_valid: bool
    sha256: str | None = None
    file_size: int = 0
    metadata: OnnxMetadata | None = None
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


class ModelValidator:
    """Performs streaming SHA-256 and ONNX header validation without running inference."""

    def __init__(self, max_size_bytes: int = DEFAULT_MAX_MODEL_BYTES) -> None:
        if max_size_bytes <= 0:
            raise ValueError("max_size_bytes must be positive")
        self._max_size_bytes = max_size_bytes

    def validate(self, path: Path) -> ValidationReport:
        if path.is_symlink():
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                errors=(f"Symlink model paths are rejected: {path.name}",),
            )
        if not path.exists():
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                errors=(f"Model file does not exist: {path.name}",),
            )
        if not path.is_file():
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                errors=(f"Model path is not a regular file: {path.name}",),
            )
        if path.suffix.lower() != ".onnx":
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                errors=(f"Unsupported file extension '{path.suffix}'; expected '.onnx'",),
            )

        try:
            file_size = path.stat().st_size
        except OSError as error:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                errors=(f"Unable to stat model file: {type(error).__name__}",),
            )

        if file_size <= 0:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                file_size=0,
                errors=("Model file is empty",),
            )
        if file_size > self._max_size_bytes:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                file_size=file_size,
                errors=(f"Model file exceeds configured limit ({self._max_size_bytes} bytes)",),
            )

        try:
            digest = compute_sha256(path)
        except OSError as error:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                file_size=file_size,
                errors=(f"Unable to read model file for hashing: {type(error).__name__}",),
            )

        return self._inspect_onnx(path, digest, file_size)

    @staticmethod
    def _inspect_onnx(path: Path, digest: str, file_size: int) -> ValidationReport:
        try:
            import onnx
        except ImportError:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                sha256=digest,
                file_size=file_size,
                errors=("ONNX library is not installed; cannot parse model header",),
            )

        try:
            model = onnx.load(str(path), load_external_data=False)
        except Exception as error:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                sha256=digest,
                file_size=file_size,
                errors=(f"Corrupted or unreadable ONNX file: {type(error).__name__}",),
            )

        graph = getattr(model, "graph", None)
        if graph is None:
            return ValidationReport(
                format_valid=False,
                metadata_valid=False,
                sha256=digest,
                file_size=file_size,
                errors=("ONNX file does not contain a computation graph",),
            )

        inputs = tuple(_extract_tensor_spec(item) for item in graph.input)
        outputs = tuple(_extract_tensor_spec(item) for item in graph.output)
        warnings: list[str] = []
        if not inputs or not outputs:
            return ValidationReport(
                format_valid=True,
                metadata_valid=False,
                sha256=digest,
                file_size=file_size,
                errors=("ONNX graph must expose at least one input and one output tensor",),
            )

        opset_version: int | None = None
        for opset in getattr(model, "opset_import", ()):
            if opset.domain in ("", "ai.onnx"):
                opset_version = int(opset.version) if opset.version > 0 else None
                break
        if opset_version is None:
            warnings.append("No default ai.onnx opset version declared")

        metadata = OnnxMetadata(
            inputs=inputs,
            outputs=outputs,
            opset_version=opset_version,
            ir_version=int(model.ir_version) if getattr(model, "ir_version", 0) > 0 else None,
            producer_name=(model.producer_name or None),
        )
        return ValidationReport(
            format_valid=True,
            metadata_valid=True,
            sha256=digest,
            file_size=file_size,
            metadata=metadata,
            warnings=tuple(warnings),
        )


def compute_sha256(path: Path) -> str:
    """Stream file contents in fixed chunks to compute lowercase SHA-256."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_tensor_spec(value_info) -> TensorSpec:
    tensor_type = value_info.type.tensor_type
    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        elif dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append("dynamic")
    if not dims:
        dims.append("scalar")

    elem_type = int(getattr(tensor_type, "elem_type", 1))
    dtype_map = {1: "float32", 2: "uint8", 3: "int8", 6: "int32", 7: "int64", 10: "float16"}
    dtype = dtype_map.get(elem_type, f"onnx_type_{elem_type}")
    return TensorSpec(name=value_info.name or "unnamed", shape=tuple(dims), dtype=dtype)
