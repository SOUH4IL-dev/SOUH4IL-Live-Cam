from pathlib import Path
import tempfile
import unittest

from souh4il_vision_studio.camera import CameraSession
from souh4il_vision_studio.domain import CaptureProfile
from souh4il_vision_studio.engine import InsightFaceImageEngine, NoEngine, ProcessingRequest


class EngineContractTests(unittest.TestCase):
    def test_no_engine_never_claims_readiness(self) -> None:
        engine = NoEngine()
        self.assertTrue(engine.validate())

    def test_missing_model_is_reported(self) -> None:
        engine = InsightFaceImageEngine(Path("missing-model.onnx"), prefer_cuda=False)
        self.assertTrue(any("not found" in issue for issue in engine.validate()))

    def test_non_onnx_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad_model = Path(directory) / "model.txt"
            bad_model.write_text("not-a-model", encoding="utf-8")
            engine = InsightFaceImageEngine(bad_model, prefer_cuda=False)
            self.assertTrue(any(".onnx" in issue for issue in engine.validate()))

    def test_invalid_camera_device_id_raises(self) -> None:
        profile = CaptureProfile()
        with self.assertRaises(ValueError):
            CameraSession("abc", profile)
        with self.assertRaises(ValueError):
            CameraSession("-1", profile)

    def test_no_engine_process_fails_explicitly(self) -> None:
        request = ProcessingRequest(
            Path("source.png"),
            Path("target.png"),
            Path("output.png"),
            {},
        )
        with self.assertRaises(RuntimeError):
            NoEngine().process(request)


if __name__ == "__main__":
    unittest.main()
