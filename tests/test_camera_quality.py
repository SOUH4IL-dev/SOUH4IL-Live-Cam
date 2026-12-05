import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from modules.video_capture import VideoCapturer


class CameraQualityTests(unittest.TestCase):
    @patch("modules.video_capture.platform.system", return_value="Linux")
    @patch("modules.video_capture.cv2.VideoCapture")
    def test_actual_mode_comes_from_captured_pixels(self, video_capture, _system):
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.getBackendName.return_value = "TEST"
        cap.get.side_effect = lambda prop: {
            3: 1920.0, 4: 1080.0, 5: 30.0,
        }.get(prop, 0.0)
        cap.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        video_capture.return_value = cap

        camera = VideoCapturer(0)
        camera._measure_fps = MagicMock(return_value=29.5)
        self.assertTrue(camera.start(1920, 1080, 30))
        self.assertEqual((camera.actual_width, camera.actual_height), (1280, 720))
        self.assertIn("camera returned 1280x720", camera.mode_message)
        self.assertEqual(camera.backend_name, "TEST")


if __name__ == "__main__":
    unittest.main()
