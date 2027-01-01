"""Model metadata, licensing, registry, validation, and importer foundation."""

from .adapters import (
    AdapterNotFoundError,
    FaceRestoreAdapter,
    FaceSwapAdapter,
    ModelAdapter,
    ModelRuntime,
    RuntimeActivation,
)
from .compatibility import (
    CompatibilityReport,
    ModelCompatibilityAnalyzer,
    is_commercial_eligible,
)
from .importer import (
    ImportErrorCode,
    ImportRequest,
    ImportResult,
    ModelImporter,
    ModelImportError,
)
from .license import LicenseStatus, ModelLicenseMetadata
from .manifest import (
    MANIFEST_SCHEMA_VERSION,
    ModelManifest,
    ModelSource,
    ModelTask,
    TensorSpec,
)
from .registry import (
    REGISTRY_SCHEMA_VERSION,
    DuplicateModelError,
    ModelRegistry,
    RegisterResult,
    RegistryCorruptionError,
    RegistryError,
    UnsupportedSchemaError,
)
from .validator import (
    DEFAULT_MAX_MODEL_BYTES,
    ModelValidator,
    OnnxMetadata,
    ValidationReport,
    compute_sha256,
)

__all__ = [
    "AdapterNotFoundError",
    "CompatibilityReport",
    "DEFAULT_MAX_MODEL_BYTES",
    "DuplicateModelError",
    "FaceRestoreAdapter",
    "FaceSwapAdapter",
    "ImportErrorCode",
    "ImportRequest",
    "ImportResult",
    "LicenseStatus",
    "MANIFEST_SCHEMA_VERSION",
    "ModelAdapter",
    "ModelCompatibilityAnalyzer",
    "ModelImportError",
    "ModelImporter",
    "ModelLicenseMetadata",
    "ModelManifest",
    "ModelRegistry",
    "ModelRuntime",
    "ModelSource",
    "ModelTask",
    "ModelValidator",
    "OnnxMetadata",
    "REGISTRY_SCHEMA_VERSION",
    "RegisterResult",
    "RegistryCorruptionError",
    "RegistryError",
    "RuntimeActivation",
    "TensorSpec",
    "UnsupportedSchemaError",
    "ValidationReport",
    "compute_sha256",
    "is_commercial_eligible",
]
