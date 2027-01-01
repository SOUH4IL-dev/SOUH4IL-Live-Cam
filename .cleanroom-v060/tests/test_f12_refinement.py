"""Comprehensive tests for Phase F12 refinement, manual mask editor, and pipeline."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from souh4il_vision_studio.engine import EngineDescriptor, NoEngine, ProcessingRequest
from souh4il_vision_studio.mask_editor import MaskCanvasWidget, MaskEditorDialog
from souh4il_vision_studio.refinement import (
    RefinedProcessingEngine,
    RefinementSettings,
    apply_blend_with_mask,
    apply_color_match,
    apply_denoise,
    apply_sharpness,
    inspect_mask,
    load_mask_png,
    refine_mask,
    save_mask_png,
)
from souh4il_vision_studio.restore_engine import OnnxFaceRestoreEngine, ProcessingMode
from souh4il_vision_studio.services import CameraDevice
from souh4il_vision_studio.settings import SettingsStore
from souh4il_vision_studio.ui import MainWindow

_APP = QApplication.instance() or QApplication([])


class _StubCatalog:
    def list_devices(self) -> list[CameraDevice]:
        return []


class PhaseF12RefinementTests(unittest.TestCase):
    def test_blend_strength_and_masks_rgb_rgba(self) -> None:
        orig = np.full((64, 80, 3), 20, dtype=np.uint8)
        proc = np.full((64, 80, 3), 220, dtype=np.uint8)

        # 0% = exact original
        out0 = apply_blend_with_mask(orig, proc, blend_strength=0)
        self.assertTrue(np.array_equal(out0, orig))
        # 50% = exact midpoint
        out50 = apply_blend_with_mask(orig, proc, blend_strength=50)
        self.assertEqual(int(out50[10, 10, 0]), 120)
        # 100% = exact processed
        out100 = apply_blend_with_mask(orig, proc, blend_strength=100)
        self.assertTrue(np.array_equal(out100, proc))

        # Empty mask leaves image unchanged even at 100%
        empty_mask = np.zeros((64, 80), dtype=np.float32)
        self.assertTrue(np.array_equal(apply_blend_with_mask(orig, proc, mask=empty_mask, blend_strength=100), orig))

        # RGBA preserves alpha channel
        orig_rgba = np.full((32, 32, 4), (10, 10, 10, 177), dtype=np.uint8)
        proc_rgba = np.full((32, 32, 4), (210, 210, 210, 255), dtype=np.uint8)
        blended_rgba = apply_blend_with_mask(orig_rgba, proc_rgba, blend_strength=50)
        self.assertEqual(int(blended_rgba[5, 5, 3]), 177)
        self.assertEqual(int(blended_rgba[5, 5, 0]), 110)

        # Dimension mismatch rejected
        with self.assertRaises(ValueError):
            apply_blend_with_mask(orig, np.zeros((10, 10, 3), dtype=np.uint8))

    def test_mask_refine_save_load_and_validation(self) -> None:
        raw = np.zeros((80, 100), dtype=np.float32)
        raw[25:55, 35:65] = 1.0
        st = inspect_mask(raw)
        self.assertFalse(st.is_empty)
        self.assertFalse(st.is_full)

        feathered = refine_mask(raw, feather_px=6, invert=False, expected_shape=(80, 100))
        self.assertTrue(0.0 < float(feathered[25, 35]) < 1.0)
        inverted = refine_mask(raw, feather_px=0, invert=True)
        self.assertEqual(float(inverted[40, 50]), 0.0)
        self.assertEqual(float(inverted[5, 5]), 1.0)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mouth_mask.png"
            save_mask_png(raw, p)
            loaded = load_mask_png(p, expected_shape=(80, 100))
            self.assertEqual(loaded.shape, (80, 100))
            self.assertGreater(float(loaded[40, 50]), 0.99)
            with self.assertRaises(ValueError):
                load_mask_png(p, expected_shape=(32, 32))
            bad = Path(d) / "bad.png"
            bad.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                load_mask_png(bad)

    def test_sharpness_denoise_and_color_match(self) -> None:
        rng = np.random.default_rng(42)
        img = np.zeros((80, 80, 3), dtype=np.uint8)
        img[:, 40:] = 180
        img[:, :40] = 40
        src_copy = img.copy()

        # Sharpness 0 = exact neutral copy
        self.assertTrue(np.array_equal(apply_sharpness(img, 0), img))
        sharp = apply_sharpness(img, 60)
        self.assertEqual(sharp.shape, img.shape)
        self.assertFalse(np.array_equal(sharp, img))
        self.assertTrue(np.array_equal(img, src_copy))  # never mutates input

        # Denoise 0 = exact neutral copy; >0 reduces synthetic noise variance
        noisy = np.clip(img.astype(np.int16) + rng.integers(-20, 21, img.shape), 0, 255).astype(np.uint8)
        self.assertTrue(np.array_equal(apply_denoise(noisy, 0), noisy))
        denoised = apply_denoise(noisy, 60)
        self.assertLess(float(np.std(denoised[:, :35].astype(np.float32))), float(np.std(noisy[:, :35].astype(np.float32))))

        # Color match preserves background when mask restricts active region
        tgt = np.full((64, 64, 3), 100, dtype=np.uint8)
        swp = np.full((64, 64, 3), 200, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.float32)
        mask[16:48, 16:48] = 1.0
        matched = apply_color_match(swp, tgt, mask=mask, strength=100)
        self.assertEqual(int(matched[0, 0, 0]), 200)  # outside mask unchanged
        self.assertAlmostEqual(int(matched[32, 32, 0]), 100, delta=2)

    def test_mask_canvas_tools_history_and_coordinate_mapping(self) -> None:
        img = np.full((120, 160, 3), 90, dtype=np.uint8)
        canvas = MaskCanvasWidget(img)
        canvas.resize(640, 480)
        canvas.fit_to_view()
        center_px = canvas.widget_to_image(QPointF(320.0, 240.0))
        self.assertAlmostEqual(center_px[0], 80.0, delta=1.0)
        self.assertAlmostEqual(center_px[1], 60.0, delta=1.0)

        # Paint -> Undo -> Redo -> Invert -> Clear
        canvas._push_history()
        canvas.paint_dab(80.0, 60.0, radius=24, is_eraser=False)
        self.assertGreater(float(canvas.mask[60, 80]), 0.9)
        canvas.undo()
        self.assertEqual(float(canvas.mask[60, 80]), 0.0)
        canvas.redo()
        self.assertGreater(float(canvas.mask[60, 80]), 0.9)
        canvas.invert_mask()
        self.assertLess(float(canvas.mask[60, 80]), 0.1)
        self.assertGreater(float(canvas.mask[5, 5]), 0.9)
        canvas.clear_mask()
        self.assertTrue(inspect_mask(canvas.mask).is_empty)

        dlg = MaskEditorDialog(img, initial_mask=None, feather_px=10, inverted=False)
        self.assertEqual(dlg.result_feather_px, 10)
        self.assertFalse(dlg.result_inverted)
        dlg.close()

    def test_refined_pipeline_order_and_preserve_original_mouth(self) -> None:
        events: list[str] = []

        class _SwapStub:
            descriptor = EngineDescriptor("swap-stub", "Swap", "1", "none", False)

            def validate(self) -> list[str]:
                return []

            def process(self, request: ProcessingRequest) -> None:
                events.append("swap")
                # Paint entire image to 200 to simulate swapped face
                cv2.imwrite(str(request.output), np.full((64, 64, 3), 200, dtype=np.uint8))

        class _EnhStub(OnnxFaceRestoreEngine):
            def __init__(self) -> None:
                super().__init__(Path("dummy.onnx"), prefer_cuda=False)

            def validate(self) -> list[str]:
                return []

            def restore_faces(self, bgr_image, **_kwargs):
                events.append("enhance")
                return np.clip(bgr_image.astype(np.int16) + 20, 0, 255).astype(np.uint8), 1

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "target.png"
            output = root / "out.png"
            cv2.imwrite(str(target), np.full((64, 64, 3), 40, dtype=np.uint8))
            mouth_mask = np.zeros((64, 64), dtype=np.float32)
            mouth_mask[24:40, 24:40] = 1.0  # manual mouth region

            req = ProcessingRequest(source=target, target=target, output=output, references={})
            cfg = RefinementSettings(
                swap_blend_strength=100,
                restore_strength=100,
                preserve_original_mouth=True,
                mask_feather_px=0,
            )
            pipe = RefinedProcessingEngine(_SwapStub(), _EnhStub(), cfg, manual_mouth_mask=mouth_mask)
            self.assertIs(pipe.mode, ProcessingMode.SWAP_THEN_ENHANCE)
            self.assertEqual(pipe.validate(), [])
            pipe.process(req)
            self.assertEqual(events, ["swap", "enhance"])
            res = cv2.imread(str(output), cv2.IMREAD_COLOR)
            # Inside manual mouth mask: original 40 + enhance 20 = 60
            self.assertEqual(int(res[32, 32, 0]), 60)
            # Outside mouth mask: swapped 200 + enhance 20 = 220
            self.assertEqual(int(res[5, 5, 0]), 220)

            # Refuse overwriting target file
            bad_req = ProcessingRequest(source=target, target=target, output=target, references={})
            with self.assertRaises(ValueError):
                pipe.process(bad_req)

    def test_ui_presets_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            win = MainWindow(_StubCatalog(), NoEngine(), SettingsStore(Path(d) / "s.json"))
            win._preset_combo.setCurrentText("Natural")
            self.assertEqual(win._blend_slider.value(), 85)
            self.assertEqual(win._sharpness_slider.value(), 10)
            win._reset_refinement()
            self.assertEqual(win._blend_slider.value(), 100)
            self.assertEqual(win._sharpness_slider.value(), 0)
            self.assertEqual(win._denoise_slider.value(), 0)
            self.assertFalse(win._preserve_mouth_chk.isChecked())
            self.assertTrue(win.close())


if __name__ == "__main__":
    unittest.main()
