"""Bounded live-camera session for the presentation layer."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable

import cv2
from PySide6.QtCore import QThread, Signal

from .domain import CaptureProfile


class CameraSession(QThread):
    frame_ready = Signal(object)
    status_changed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        device_id: str,
        profile: CaptureProfile,
        frame_transform: Callable[[object], object] | None = None,
    ) -> None:
        super().__init__()
        try:
            device_index = int(device_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid camera device identifier: {device_id}") from error
        if device_index < 0:
            raise ValueError(f"Camera device identifier must be non-negative: {device_id}")
        self._device_index = device_index
        self._profile = profile
        self._frame_transform = frame_transform
        self._stop = threading.Event()

    def stop(self, timeout_ms: int = 3000) -> bool:
        self._stop.set()
        return self.wait(timeout_ms)

    def run(self) -> None:
        capture = (
            cv2.VideoCapture(self._device_index, cv2.CAP_DSHOW)
            if sys.platform == "win32"
            else cv2.VideoCapture(self._device_index)
        )
        if not capture.isOpened() and sys.platform == "win32":
            capture.release()
            capture = cv2.VideoCapture(self._device_index)
        if not capture.isOpened():
            capture.release()
            self.failed.emit(f"Unable to open camera {self._device_index + 1}")
            return

        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._profile.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._profile.height)
            actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            self.status_changed.emit(
                f"Camera active: {actual_width} × {actual_height}"
                + (f" @ {actual_fps:.1f} FPS" if actual_fps > 0 else "")
            )
            while not self._stop.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    self.failed.emit("Camera stopped returning frames")
                    return
                if self._frame_transform is not None:
                    frame = self._frame_transform(frame)
                self.frame_ready.emit(frame)
        except Exception as error:
            self.failed.emit(f"Camera failure: {error}")
        finally:
            capture.release()
            self.status_changed.emit("Camera stopped")
