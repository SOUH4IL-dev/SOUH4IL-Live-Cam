"""Application ports and safe local service implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class CameraDevice:
    identifier: str
    display_name: str


class CameraCatalog(Protocol):
    def list_devices(self) -> list[CameraDevice]: ...


class OpenCVCameraCatalog:
    """Best-effort bounded camera discovery without opening a live stream."""

    def __init__(self, max_devices: int = 8) -> None:
        self._max_devices = max_devices

    def list_devices(self) -> list[CameraDevice]:
        try:
            import cv2
        except ImportError:
            return []

        devices: list[CameraDevice] = []
        for index in range(self._max_devices):
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            try:
                if capture.isOpened():
                    devices.append(CameraDevice(str(index), f"Camera {index + 1}"))
            finally:
                capture.release()
        return devices
