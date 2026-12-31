"""Model metadata, licensing, and local registry foundation (Phase F2)."""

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

__all__ = [
    "DuplicateModelError",
    "LicenseStatus",
    "MANIFEST_SCHEMA_VERSION",
    "ModelLicenseMetadata",
    "ModelManifest",
    "ModelRegistry",
    "ModelSource",
    "ModelTask",
    "REGISTRY_SCHEMA_VERSION",
    "RegisterResult",
    "RegistryCorruptionError",
    "RegistryError",
    "TensorSpec",
    "UnsupportedSchemaError",
]
