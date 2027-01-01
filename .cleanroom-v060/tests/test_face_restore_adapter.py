"""Unit tests for FaceRestoreAdapter, OnnxFaceRestoreEngine, and ChainedEnhanceEngine."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from souh4il_vision_studio.engine import EngineDescriptor, ProcessingRequest
from souh4il_vision_studio.models import (
    FaceRestoreAdapter,
    LicenseStatus,
    ModelLicenseMetadata,
    ModelManifest,
    ModelRuntime,
    ModelSource,
    ModelTask,
    TensorSpec,
)
from souh4il_vision_studio.restore_engine import ChainedEnhanceEngine, OnnxFaceRestoreEngine


def _manifest(
    model_id: str,
    task: ModelTask,
    inputs: tuple[TensorSpec, ...],
    outputs: tuple[TensorSpec, ...],
    enabled: bool = True,
) -> ModelManifest:
    return ModelManifest(
        model_id=model_id,
        display_name=model_id,
        task=task,
        filename=f"{model_id}.onnx",
        sha256="a" * 64,
        file_size=1024,
        inputs=inputs,
        outputs=outputs,
        source=ModelSource.APP_MANAGED,
        license=ModelLicenseMetadata(status=LicenseStatus.NON_COMMERCIAL),
        enabled=enabled,
    )


class FaceRestoreAdapterTests(unittest.TestCase):
    def test_can_handle_supported_and_unsupported_signatures(self) -> None:
        adapter = FaceRestoreAdapter()
        gfpgan = _manifest(
            "gfpgan-1024",
            ModelTask.FACE_ENHANCE,
            (TensorSpec("input", (1, 3, 512, 512), "float32"),),
            (TensorSpec("output", (1, 3, 1024, 1024), "float32"),),
        )
        gpen512 = _manifest(
            "gpen-bfr-512",
            ModelTask.FACE_RESTORE,
            (TensorSpec("input", (1, 3, 512, 512), "float32"),),
            (TensorSpec("output", (1, 3, 512, 512), "float32"),),
        )
        gpen256 = _manifest(
            "gpen-bfr-256",
            ModelTask.FACE_RESTORE,
            (
                TensorSpec("input", (1, 3, 256, 256), "float32"),
                TensorSpec("init_weight", (32, 3, 3, 3), "float32"),
            ),
            (TensorSpec("output", (1, 3, 256, 256), "float32"),),
        )
        disabled = _manifest(
            "gfpgan-disabled",
            ModelTask.FACE_ENHANCE,
            (TensorSpec("input", (1, 3, 512, 512), "float32"),),
            (TensorSpec("output", (1, 3, 1024, 1024), "float32"),),
            enabled=False,
        )
        wrong_out = _manifest(
            "wrong-out",
            ModelTask.FACE_RESTORE,
            (TensorSpec("input", (1, 3, 512, 512), "float32"),),
            (TensorSpec("output", (1, 3, 256, 256), "float32"),),
        )

        self.assertTrue(adapter.can_handle(gfpgan))
        self.assertTrue(adapter.can_handle(gpen512))
        self.assertTrue(adapter.can_handle(gpen256))
        self.assertFalse(adapter.can_handle(disabled))
        self.assertFalse(adapter.can_handle(wrong_out))

        runtime = ModelRuntime()
        self.assertEqual(runtime.find_adapter(gfpgan).adapter_id, "onnx-face-restore-v1")
        with patch.object(
            ModelRuntime, "available_providers", return_value=("CPUExecutionProvider",)
        ):
            act = runtime.activate(gpen512, Path("gpen-512.onnx"), prefer_cuda=True)
        self.assertIsInstance(act.engine, OnnxFaceRestoreEngine)
        self.assertIsNotNone(act.fallback_warning)

    def test_preprocess_postprocess_roundtrip_and_errors(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :, 0] = 30   # B
        img[:, :, 1] = 128  # G
        img[:, :, 2] = 220  # R

        blob = OnnxFaceRestoreEngine.preprocess_bgr(img, 256)
        self.assertEqual(blob.shape, (1, 3, 256, 256))
        self.assertEqual(blob.dtype, np.float32)
        self.assertTrue(-1.0 <= float(blob.min()) <= float(blob.max()) <= 1.0)

        restored = OnnxFaceRestoreEngine.postprocess_to_bgr(blob, target_size=(160, 120))
        self.assertEqual(restored.shape, (120, 160, 3))
        self.assertEqual(restored.dtype, np.uint8)
        self.assertTrue(np.allclose(restored, img, atol=2))

        with self.assertRaises(ValueError):
            OnnxFaceRestoreEngine.preprocess_bgr(np.zeros((10, 10), dtype=np.uint8), 256)

        nan_tensor = np.full((1, 3, 256, 256), np.nan, dtype=np.float32)
        with self.assertRaises(RuntimeError):
            OnnxFaceRestoreEngine.postprocess_to_bgr(nan_tensor)

    def test_validate_rejects_missing_and_non_onnx(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            bad_ext = Path(d) / "model.bin"
            bad_ext.write_bytes(b"not onnx")
            issues_missing = OnnxFaceRestoreEngine(Path(d) / "missing.onnx", prefer_cuda=False).validate()
            self.assertTrue(any("not found" in msg.lower() for msg in issues_missing))
            issues_ext = OnnxFaceRestoreEngine(bad_ext, prefer_cuda=False).validate()
            self.assertTrue(any(".onnx" in msg.lower() for msg in issues_ext))

    def test_chained_enhance_engine_runs_primary_then_enhancer(self) -> None:
        import cv2

        class _DummyPrimary:
            descriptor = EngineDescriptor("dummy", "Dummy", "1", "none", False)

            def validate(self) -> list[str]:
                return []

            def process(self, request: ProcessingRequest) -> None:
                arr = np.full((64, 64, 3), 100, dtype=np.uint8)
                cv2.imwrite(str(request.output), arr)

        class _DummyEnhancer(OnnxFaceRestoreEngine):
            def __init__(self) -> None:
                super().__init__(Path("dummy.onnx"), prefer_cuda=False)

            def validate(self) -> list[str]:
                return []

            def restore_faces(
                self,
                bgr_image,
                *,
                detector_size: int = 640,
                many_faces: bool = True,
                blend_strength: float = 1.0,
                detector=None,
            ):
                return np.clip(bgr_image.astype(np.int16) + 20, 0, 255).astype(np.uint8), 1

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.png"
            req = ProcessingRequest(
                source=Path(d) / "s.png",
                target=Path(d) / "t.png",
                output=out,
                references={},
            )
            chain = ChainedEnhanceEngine(_DummyPrimary(), _DummyEnhancer())
            self.assertEqual(chain.validate(), [])
            chain.process(req)
            final = cv2.imread(str(out), cv2.IMREAD_COLOR)
            self.assertIsNotNone(final)
            self.assertEqual(int(final[0, 0, 0]), 120)

    def test_restore_faces_handles_no_face_and_feathered_mask(self) -> None:
        from souh4il_vision_studio.restore_engine import build_feathered_mask

        mask = build_feathered_mask(256)
        self.assertEqual(mask.shape, (256, 256))
        self.assertEqual(float(mask[0, 0]), 0.0)
        self.assertEqual(float(mask[-1, -1]), 0.0)
        self.assertGreater(float(mask[128, 128]), 0.99)

        class _NoFaceDetector:
            def get(self, _img):
                return []

        class _NoLoadEngine(OnnxFaceRestoreEngine):
            def load(self) -> None:
                pass

        eng = _NoLoadEngine(Path("dummy.onnx"), prefer_cuda=False)
        img = np.full((128, 160, 3), 77, dtype=np.uint8)
        out, count = eng.restore_faces(img, detector=_NoFaceDetector())
        self.assertEqual(count, 0)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.array_equal(out, img))


if __name__ == "__main__":
    unittest.main()
