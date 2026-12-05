from pathlib import Path
import unittest

from souh4il_vision_studio.domain import CaptureProfile, WorkspaceState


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


if __name__ == "__main__":
    unittest.main()
