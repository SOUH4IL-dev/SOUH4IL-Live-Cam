"""Explicit tensor-signature compatibility analysis and license gating (Phase F3.0)."""

from __future__ import annotations

from dataclasses import dataclass

from .license import LicenseStatus, ModelLicenseMetadata
from .manifest import ModelTask
from .validator import ValidationReport


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Separates format/metadata validity from task, adapter, and runtime readiness."""

    format_valid: bool
    metadata_valid: bool
    task: ModelTask
    adapter_available: bool
    adapter_id: str | None
    runtime_compatibility_verified: bool
    notes: str


class ModelCompatibilityAnalyzer:
    """Identifies known model families strictly from tensor signatures, never filename."""

    def analyze(self, report: ValidationReport) -> CompatibilityReport:
        if not report.format_valid or not report.metadata_valid or report.metadata is None:
            return CompatibilityReport(
                format_valid=report.format_valid,
                metadata_valid=report.metadata_valid,
                task=ModelTask.UNKNOWN,
                adapter_available=False,
                adapter_id=None,
                runtime_compatibility_verified=False,
                notes="Model failed format or metadata validation",
            )

        inputs = report.metadata.inputs
        outputs = report.metadata.outputs
        input_shapes = {spec.shape for spec in inputs}
        output_shapes = [spec.shape for spec in outputs]

        # Face-swap signature (e.g. inswapper_128.onnx): target [1,3,128,128] + source [1,512] -> [1,3,128,128]
        if (
            len(inputs) == 2
            and (1, 3, 128, 128) in input_shapes
            and (1, 512) in input_shapes
            and output_shapes == [(1, 3, 128, 128)]
        ):
            return CompatibilityReport(
                format_valid=True,
                metadata_valid=True,
                task=ModelTask.FACE_SWAP,
                adapter_available=True,
                adapter_id="insightface-image-v1",
                runtime_compatibility_verified=False,
                notes="Matches face-swap tensor signature; runtime verification not yet executed",
            )

        # Face-enhance signature (e.g. gfpgan-1024.onnx): [1,3,512,512] -> [1,3,1024,1024]
        if (
            len(inputs) == 1
            and inputs[0].shape == (1, 3, 512, 512)
            and output_shapes == [(1, 3, 1024, 1024)]
        ):
            return CompatibilityReport(
                format_valid=True,
                metadata_valid=True,
                task=ModelTask.FACE_ENHANCE,
                adapter_available=True,
                adapter_id="onnx-face-restore-v1",
                runtime_compatibility_verified=False,
                notes=(
                    "Matches 512->1024 face-enhancement signature (INTERNAL TESTING ONLY); "
                    "supported by FaceRestoreAdapter"
                ),
            )

        # Face-restore 512 signature (e.g. GPEN-BFR-512.onnx): [1,3,512,512] -> [1,3,512,512]
        if (
            len(inputs) == 1
            and inputs[0].shape == (1, 3, 512, 512)
            and output_shapes == [(1, 3, 512, 512)]
        ):
            return CompatibilityReport(
                format_valid=True,
                metadata_valid=True,
                task=ModelTask.FACE_RESTORE,
                adapter_available=True,
                adapter_id="onnx-face-restore-v1",
                runtime_compatibility_verified=False,
                notes=(
                    "Matches 512->512 face-restoration signature (INTERNAL TESTING ONLY); "
                    "supported by FaceRestoreAdapter"
                ),
            )

        # Face-restore 256 signature (e.g. GPEN-BFR-256.onnx): primary input [1,3,256,256] -> [1,3,256,256]
        # Note: opset-10 exports may expose initializer tensors as additional graph inputs.
        if (
            (1, 3, 256, 256) in input_shapes
            and output_shapes == [(1, 3, 256, 256)]
        ):
            return CompatibilityReport(
                format_valid=True,
                metadata_valid=True,
                task=ModelTask.FACE_RESTORE,
                adapter_available=True,
                adapter_id="onnx-face-restore-v1",
                runtime_compatibility_verified=False,
                notes=(
                    "Matches 256->256 face-restoration signature (INTERNAL TESTING ONLY); "
                    "supported by FaceRestoreAdapter"
                ),
            )

        return CompatibilityReport(
            format_valid=True,
            metadata_valid=True,
            task=ModelTask.UNKNOWN,
            adapter_available=False,
            adapter_id=None,
            runtime_compatibility_verified=False,
            notes="Valid ONNX metadata, but tensor signature does not match any supported task",
        )


def is_commercial_eligible(license_metadata: ModelLicenseMetadata) -> bool:
    """Return True strictly for explicitly APPROVED licenses with evidence."""
    return (
        license_metadata.status is LicenseStatus.APPROVED
        and license_metadata.commercial_use_allowed is True
        and bool(license_metadata.evidence_reference)
    )
