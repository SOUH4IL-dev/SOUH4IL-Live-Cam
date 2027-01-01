"""Offscreen GUI regression & responsive layout tests for Phase F8."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from souh4il_vision_studio.engine import NoEngine
from souh4il_vision_studio.services import CameraDevice
from souh4il_vision_studio.settings import SettingsStore
from souh4il_vision_studio.ui import MainWindow

_APP = QApplication.instance() or QApplication([])


class _StubCatalog:
    def list_devices(self) -> list[CameraDevice]:
        return [CameraDevice("0", "USB2.0 HD UVC WebCam")]


class PhaseF8UITests(unittest.TestCase):
    def test_responsive_resolutions_and_controls(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            win = MainWindow(_StubCatalog(), NoEngine(), SettingsStore(Path(d) / "s.json"))
            for w, h in ((1280, 720), (1360, 768), (1600, 900), (1920, 1080)):
                win.resize(w, h)
                win.show()
                _APP.processEvents()
                self.assertEqual((win.width(), win.height()), (w, h))
            self.assertEqual(win.windowTitle(), "Vision-Studio")
            self.assertEqual(win._state_pill.text(), "No Model")
            self.assertFalse(win._process.isEnabled())
            self.assertFalse(win._source[3].isEnabled())  # Clear source
            self.assertFalse(win._target[3].isEnabled())  # Clear target
            self.assertFalse(win._open_output_btn.isEnabled())
            self.assertFalse(win._progress.isVisible())
            self.assertTrue(win.close())

    def test_clear_buttons_and_processing_failure_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            win = MainWindow(_StubCatalog(), NoEngine(), SettingsStore(Path(d) / "s.json"))
            win._state.source_path = Path(d) / "s.png"
            win._source[3].setEnabled(True)
            win._clear_source()
            self.assertIsNone(win._state.source_path)
            self.assertFalse(win._source[3].isEnabled())

            win._state.target_path = Path(d) / "t.mp4"
            win._target[3].setEnabled(True)
            win._clear_target()
            self.assertIsNone(win._state.target_path)
            self.assertFalse(win._target[3].isEnabled())

            win._processing_failed("simulated error")
            self.assertEqual(win._state_pill.text(), "Failed")
            self.assertIn("simulated error", win._status.text())
            self.assertTrue(win.close())

    def test_enhance_model_clear_and_output_folder_state(self) -> None:
        from souh4il_vision_studio.restore_engine import OnnxFaceRestoreEngine

        with tempfile.TemporaryDirectory() as d:
            win = MainWindow(_StubCatalog(), NoEngine(), SettingsStore(Path(d) / "s.json"))
            self.assertFalse(win._clear_enhance_btn.isEnabled())
            self.assertIn("None", win._enhance_state.text())

            win._enhance_engine = OnnxFaceRestoreEngine(Path(d) / "gfpgan-1024.onnx", prefer_cuda=False)
            win._enhance_state.setText("Enhancer: gfpgan-1024.onnx (INTERNAL TESTING)")
            win._clear_enhance_btn.setEnabled(True)
            win._clear_enhance_engine()
            self.assertIsNone(win._enhance_engine)
            self.assertFalse(win._clear_enhance_btn.isEnabled())
            self.assertIn("None", win._enhance_state.text())

            out_file = Path(d) / "result.png"
            out_file.write_bytes(b"ok")
            win._processing_succeeded(str(out_file))
            self.assertEqual(win._state_pill.text(), "Completed")
            self.assertTrue(win._open_output_btn.isEnabled())
            self.assertTrue(win.close())


if __name__ == "__main__":
    unittest.main()
