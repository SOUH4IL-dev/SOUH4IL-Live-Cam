"""Unit and offscreen Qt tests for Phase F4 (Model Hub UI) and F5 (Adapters & Runtime)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from souh4il_vision_studio.model_hub_ui import ModelHubWidget
from souh4il_vision_studio.models import (
    AdapterNotFoundError,
    FaceSwapAdapter,
    LicenseStatus,
    ModelLicenseMetadata,
    ModelManifest,
    ModelRegistry,
    ModelRuntime,
    ModelSource,
    ModelTask,
    TensorSpec,
)

_APP = QApplication.instance() or QApplication([])
_SHA_SWAP = "1" * 64
_SHA_RESTORE = "2" * 64


def _swap_manifest() -> ModelManifest:
    return ModelManifest(
        model_id="swap-1",
        display_name="Swap 128",
        task=ModelTask.FACE_SWAP,
        filename="swap.onnx",
        sha256=_SHA_SWAP,
        file_size=1024 * 1024,
        inputs=(
            TensorSpec("target", (1, 3, 128, 128), "float32"),
            TensorSpec("source", (1, 512), "float32"),
        ),
        outputs=(TensorSpec("output", (1, 3, 128, 128), "float32"),),
        source=ModelSource.ORIGINAL_PRESERVED,
        license=ModelLicenseMetadata(status=LicenseStatus.NON_COMMERCIAL),
    )


def _restore_manifest() -> ModelManifest:
    return ModelManifest(
        model_id="restore-512",
        display_name="Restore 512",
        task=ModelTask.FACE_RESTORE,
        filename="restore.onnx",
        sha256=_SHA_RESTORE,
        file_size=2 * 1024 * 1024,
        inputs=(TensorSpec("input", (1, 3, 512, 512), "float32"),),
        outputs=(TensorSpec("output", (1, 3, 512, 512), "float32"),),
        source=ModelSource.USER_IMPORTED,
        license=ModelLicenseMetadata(status=LicenseStatus.UNKNOWN),
    )


class PhaseF4F5Tests(unittest.TestCase):
    def test_adapter_matching_and_cuda_fallback_warning(self) -> None:
        runtime = ModelRuntime((FaceSwapAdapter(),))
        swap = _swap_manifest()
        restore = _restore_manifest()

        self.assertIsNotNone(runtime.find_adapter(swap))
        self.assertIsNone(runtime.find_adapter(restore))

        with self.assertRaises(AdapterNotFoundError):
            runtime.activate(restore, Path("restore.onnx"), prefer_cuda=False)

        with patch.object(
            ModelRuntime, "available_providers", return_value=("CPUExecutionProvider",)
        ):
            act = runtime.activate(swap, Path("swap.onnx"), prefer_cuda=True)
        self.assertEqual(act.adapter_id, "insightface-image-v1")
        self.assertIsNotNone(act.fallback_warning)
        self.assertIn("CPU", act.fallback_warning or "")

    def test_model_hub_widget_renders_badges_and_activates(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reg = ModelRegistry(root / "reg.json")
            reg.register(_swap_manifest())
            reg.register(_restore_manifest())
            unknown = ModelManifest(
                model_id="aaa-unknown",
                display_name="Unknown Task",
                task=ModelTask.UNKNOWN,
                filename="unknown.onnx",
                sha256="3" * 64,
                file_size=512,
                inputs=(TensorSpec("x", (1, 10), "float32"),),
                outputs=(TensorSpec("y", (1, 10), "float32"),),
                source=ModelSource.USER_IMPORTED,
                license=ModelLicenseMetadata(status=LicenseStatus.UNKNOWN),
            )
            reg.register(unknown)
            reg.save()
            hub = ModelHubWidget(reg, root / "managed")
            self.assertEqual(hub._table.rowCount(), 3)

            # Sorted by model_id: aaa-unknown (row 0), restore-512 (row 1), swap-1 (row 2)
            self.assertEqual(hub._table.item(0, 4).text(), "UNKNOWN")
            self.assertEqual(hub._table.item(0, 5).text(), "Adapter Required")
            self.assertEqual(hub._table.item(1, 4).text(), "UNKNOWN")
            self.assertEqual(hub._table.item(1, 5).text(), "onnx-face-restore-v1")
            self.assertEqual(hub._table.item(2, 4).text(), "NON_COMMERCIAL")
            self.assertEqual(hub._table.item(2, 5).text(), "insightface-image-v1")

            captured: list[str] = []
            hub.model_activated.connect(lambda m, _p: captured.append(m.model_id))
            hub._table.selectRow(2)
            # Missing file must be rejected before activation
            hub._activate_selected()
            self.assertEqual(captured, [])
            self.assertIn("missing", hub._status.text().lower())

            # Tampered file (SHA-256 mismatch) must be rejected before activation
            managed = root / "managed"
            managed.mkdir(exist_ok=True)
            model_file = managed / "swap.onnx"
            model_file.write_bytes(b"tampered-bytes")
            hub._activate_selected()
            self.assertEqual(captured, [])
            self.assertIn("sha-256", hub._status.text().lower())

            # Valid matching SHA-256 activates cleanly
            import hashlib

            valid_bytes = b"verified-model-bytes"
            model_file.write_bytes(valid_bytes)
            good_manifest = ModelManifest(
                model_id="swap-good",
                display_name="Swap Good",
                task=ModelTask.FACE_SWAP,
                filename="swap.onnx",
                sha256=hashlib.sha256(valid_bytes).hexdigest(),
                file_size=len(valid_bytes),
                inputs=(
                    TensorSpec("target", (1, 3, 128, 128), "float32"),
                    TensorSpec("source", (1, 512), "float32"),
                ),
                outputs=(TensorSpec("output", (1, 3, 128, 128), "float32"),),
                source=ModelSource.APP_MANAGED,
                license=ModelLicenseMetadata(status=LicenseStatus.UNKNOWN),
            )
            reg.register(good_manifest)
            hub.refresh()
            # Sorted: aaa-unknown (0), restore-512 (1), swap-1 (2), swap-good (3)
            hub._table.selectRow(3)
            hub._activate_selected()
            self.assertEqual(captured, ["swap-good"])
            hub.close()

    def test_model_hub_auto_discovers_external_local_models(self) -> None:
        from test_model_importer import _write_synthetic_onnx

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ext_dir = root / "live_cam_models"
            ext_dir.mkdir()
            _write_synthetic_onnx(
                ext_dir / "inswapper_128.onnx",
                [("target", [1, 3, 128, 128]), ("source", [1, 512])],
                [("output", [1, 3, 128, 128])],
            )
            _write_synthetic_onnx(
                ext_dir / "gfpgan-1024.onnx",
                [("input", [1, 3, 512, 512])],
                [("output", [1, 3, 1024, 1024])],
            )
            reg = ModelRegistry(root / "reg.json")
            hub = ModelHubWidget(reg, root / "managed", extra_model_dirs=(ext_dir,))
            self.assertEqual(hub._table.rowCount(), 2)
            # Sorted: gfpgan-1024 (row 0), inswapper_128 (row 1)
            self.assertEqual(hub._table.item(0, 4).text(), "UNKNOWN")
            self.assertEqual(hub._table.item(0, 5).text(), "onnx-face-restore-v1")
            self.assertEqual(hub._table.item(1, 4).text(), "NON_COMMERCIAL")
            self.assertEqual(hub._table.item(1, 5).text(), "insightface-image-v1")

            captured: list[tuple[str, Path]] = []
            hub.model_activated.connect(lambda m, p: captured.append((m.model_id, p)))
            hub._table.selectRow(0)
            hub._activate_selected()
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0][1].resolve(), (ext_dir / "gfpgan-1024.onnx").resolve())
            hub.close()


if __name__ == "__main__":
    unittest.main()
