"""Phase F10 tests for independent Face Swap & Face Enhancement model selection."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import onnx
from onnx import TensorProto, helper
from PySide6.QtWidgets import QApplication

from souh4il_vision_studio.engine import InsightFaceImageEngine, NoEngine
from souh4il_vision_studio.restore_engine import (
    OnnxFaceRestoreEngine,
    ProcessingMode,
    resolve_processing_mode,
)
from souh4il_vision_studio.services import CameraDevice
from souh4il_vision_studio.settings import SettingsStore, UserSettings
from souh4il_vision_studio.ui import MainWindow

_APP = QApplication.instance() or QApplication([])


class _StubCatalog:
    def list_devices(self) -> list[CameraDevice]:
        return []


def _write_onnx(path: Path, inputs: list[tuple[str, list[int]]], outputs: list[tuple[str, list[int]]]) -> None:
    ins = [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs]
    outs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs]
    g = helper.make_graph([helper.make_node("Identity", [inputs[0][0]], [outputs[0][0]])], "g", ins, outs)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)]), str(path))


class PhaseF10IndependentModelsTests(unittest.TestCase):
    def test_resolve_processing_mode_all_four_combinations(self) -> None:
        swap = InsightFaceImageEngine(Path("swap.onnx"), prefer_cuda=False)
        enh = OnnxFaceRestoreEngine(Path("gfpgan.onnx"), prefer_cuda=False)

        self.assertIs(resolve_processing_mode(None, None), ProcessingMode.NONE)
        self.assertIs(resolve_processing_mode(NoEngine(), None), ProcessingMode.NONE)
        self.assertIs(resolve_processing_mode(swap, None), ProcessingMode.SWAP_ONLY)
        self.assertIs(resolve_processing_mode(None, enh), ProcessingMode.ENHANCE_ONLY)
        self.assertIs(resolve_processing_mode(NoEngine(), enh), ProcessingMode.ENHANCE_ONLY)
        self.assertIs(resolve_processing_mode(swap, enh), ProcessingMode.SWAP_THEN_ENHANCE)

    def test_independent_selectors_and_cross_adapter_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            swap_path = root / "inswapper_128.onnx"
            enh_path = root / "gfpgan-1024.onnx"
            target_img = root / "target.png"
            source_img = root / "source.png"
            target_img.write_bytes(b"img")
            source_img.write_bytes(b"img")

            _write_onnx(
                swap_path,
                [("target", [1, 3, 128, 128]), ("source", [1, 512])],
                [("output", [1, 3, 128, 128])],
            )
            _write_onnx(
                enh_path,
                [("input", [1, 3, 512, 512])],
                [("output", [1, 3, 1024, 1024])],
            )

            store = SettingsStore(root / "settings.json")
            win = MainWindow(_StubCatalog(), NoEngine(), store)
            # Default: both None
            self.assertIs(win._current_mode(), ProcessingMode.NONE)
            self.assertIn("None", win._mode_label.text())
            self.assertFalse(win._process.isEnabled())

            # Cross-adapter rejection: enhance model into swap selector must fail
            win._apply_swap_model_path(enh_path)
            self.assertIs(win._current_mode(), ProcessingMode.NONE)
            self.assertIn("rejected", win._status.text().lower())

            # Cross-adapter rejection: swap model into enhance selector must fail
            win._apply_enhance_model_path(swap_path)
            self.assertIs(win._current_mode(), ProcessingMode.NONE)
            self.assertIn("rejected", win._status.text().lower())

            # Enhance-only mode works with target ONLY (no source required!)
            win._state.target_path = target_img
            win._apply_enhance_model_path(enh_path)
            self.assertIs(win._current_mode(), ProcessingMode.ENHANCE_ONLY)
            self.assertIsInstance(win._engine, NoEngine)
            self.assertTrue(win._process.isEnabled())

            # Select swap model -> transitions to SWAP_THEN_ENHANCE without losing enhance model!
            win._apply_swap_model_path(swap_path)
            self.assertIs(win._current_mode(), ProcessingMode.SWAP_THEN_ENHANCE)
            self.assertIsNotNone(win._enhance_engine)
            # Source missing -> Process disabled until source selected
            self.assertFalse(win._process.isEnabled())
            win._state.source_path = source_img
            win._refresh_readiness()
            self.assertTrue(win._process.isEnabled())

            # Clear enhance -> transitions to SWAP_ONLY without losing swap model!
            win._clear_enhance_engine()
            self.assertIs(win._current_mode(), ProcessingMode.SWAP_ONLY)
            self.assertIsInstance(win._engine, InsightFaceImageEngine)
            self.assertIsNone(win._enhance_engine)

            # Clear swap -> back to NONE
            win._clear_swap_engine()
            self.assertIs(win._current_mode(), ProcessingMode.NONE)
            self.assertFalse(win._process.isEnabled())
            self.assertTrue(win.close())

    def test_unique_output_filename_and_settings_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "portrait.png"
            target.write_bytes(b"src")
            first = MainWindow._suggest_unique_output(target, is_video=False)
            self.assertEqual(first.name, "portrait-vision.png")
            first.write_bytes(b"existing")
            second = MainWindow._suggest_unique_output(target, is_video=False)
            self.assertEqual(second.name, "portrait-vision-2.png")

            store = SettingsStore(root / "settings.json")
            saved = UserSettings(
                model_path="C:/swap.onnx",
                prefer_cuda=False,
                enhance_model_path="C:/gfpgan.onnx",
                output_dir="C:/out",
            )
            store.save(saved)
            loaded, warning = store.load()
            self.assertIsNone(warning)
            self.assertEqual(loaded.model_path, "C:/swap.onnx")
            self.assertEqual(loaded.enhance_model_path, "C:/gfpgan.onnx")
            self.assertEqual(loaded.output_dir, "C:/out")
            self.assertFalse(loaded.prefer_cuda)


if __name__ == "__main__":
    unittest.main()
