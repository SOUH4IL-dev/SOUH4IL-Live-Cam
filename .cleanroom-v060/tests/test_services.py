import unittest

from souh4il_vision_studio.services import OpenCVCameraCatalog


class CameraCatalogTests(unittest.TestCase):
    def test_real_names_keep_directshow_indices(self) -> None:
        devices = OpenCVCameraCatalog._named_devices(
            ["USB2.0 HD UVC WebCam", "OBS Virtual Camera"]
        )
        self.assertEqual([device.identifier for device in devices], ["0", "1"])
        self.assertEqual(
            [device.display_name for device in devices],
            ["USB2.0 HD UVC WebCam", "OBS Virtual Camera"],
        )

    def test_duplicate_names_are_disambiguated(self) -> None:
        devices = OpenCVCameraCatalog._named_devices(["USB Camera", "USB Camera"])
        self.assertEqual(
            [device.display_name for device in devices],
            ["USB Camera (1)", "USB Camera (2)"],
        )


if __name__ == "__main__":
    unittest.main()
