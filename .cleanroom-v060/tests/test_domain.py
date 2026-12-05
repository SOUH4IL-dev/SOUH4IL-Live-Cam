from pathlib import Path
import unittest

from souh4il_vision_studio.domain import CaptureProfile, ReferencePose, WorkspaceState


class CaptureProfileTests(unittest.TestCase):
    def test_rejects_unsupported_detector_size(self) -> None:
        with self.assertRaises(ValueError):
            CaptureProfile(detector_size=123)

    def test_default_profile_is_valid(self) -> None:
        profile = CaptureProfile()
        self.assertEqual((profile.width, profile.height), (1280, 720))


class WorkspaceStateTests(unittest.TestCase):
    def test_missing_files_are_not_processing_ready(self) -> None:
        state = WorkspaceState(
            source_path=Path("missing-source.png"),
            target_path=Path("missing-target.mp4"),
        )
        self.assertFalse(state.file_processing_ready)

    def test_front_reference_also_becomes_source(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "front.png"
            reference.touch()
            state = WorkspaceState()
            state.set_reference(ReferencePose.FRONT, reference)
            self.assertEqual(state.source_path, reference)
            self.assertEqual(state.reference_paths[ReferencePose.FRONT], reference)


if __name__ == "__main__":
    unittest.main()
