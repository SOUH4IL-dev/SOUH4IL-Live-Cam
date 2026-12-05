import os
import tempfile
import sys
import types
import unittest
from unittest.mock import patch

sys.modules.setdefault(
    "onnxruntime",
    types.SimpleNamespace(preload_dlls=lambda: None),
)
sys.modules.setdefault(
    "cv2",
    types.SimpleNamespace(
        IMREAD_COLOR=1,
        imdecode=lambda *_args, **_kwargs: None,
        imencode=lambda *_args, **_kwargs: (False, None),
    ),
)
sys.modules.setdefault(
    "numpy",
    types.SimpleNamespace(uint8=object, fromfile=lambda *_args, **_kwargs: b""),
)

from modules import model_downloader
from modules import utilities


class _Response:
    status = 200
    headers = {"Content-Length": "3"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __init__(self):
        self._chunks = iter((b"abc", b""))

    def read(self, _size):
        return next(self._chunks)


class ModelDownloaderTlsTests(unittest.TestCase):
    def test_download_uses_default_verified_tls_context(self):
        with tempfile.TemporaryDirectory() as directory:
            target = os.path.join(directory, "model.onnx")
            with patch.object(
                model_downloader.urllib.request,
                "urlopen",
                return_value=_Response(),
            ) as urlopen:
                self.assertTrue(
                    model_downloader._download(
                        "model.onnx", "https://example.invalid/model.onnx", target, 3
                    )
                )

            with open(target, "rb") as handle:
                self.assertEqual(handle.read(), b"abc")
            self.assertEqual(urlopen.call_args.kwargs, {"timeout": 60})

    def test_conditional_download_uses_default_verified_tls_context(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                utilities.urllib.request,
                "urlopen",
                return_value=_Response(),
            ) as urlopen:
                utilities.conditional_download(
                    directory, ["https://example.invalid/model.onnx"]
                )

            with open(os.path.join(directory, "model.onnx"), "rb") as handle:
                self.assertEqual(handle.read(), b"abc")
            self.assertEqual(urlopen.call_args.kwargs, {})


if __name__ == "__main__":
    unittest.main()
