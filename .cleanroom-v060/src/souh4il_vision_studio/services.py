"""Application ports and safe local service implementations."""

from __future__ import annotations

from dataclasses import dataclass
import platform
from typing import Protocol


@dataclass(frozen=True, slots=True)
class CameraDevice:
    identifier: str
    display_name: str


class CameraCatalog(Protocol):
    def list_devices(self) -> list[CameraDevice]: ...


class OpenCVCameraCatalog:
    """Enumerate stable camera names and preserve backend index mapping."""

    def __init__(self, max_devices: int = 8) -> None:
        self._max_devices = max_devices

    def list_devices(self) -> list[CameraDevice]:
        if platform.system() == "Windows":
            directshow_devices = self._list_directshow_devices()
            if directshow_devices:
                return self._named_devices(directshow_devices)

        try:
            import cv2
        except ImportError:
            return []

        devices: list[CameraDevice] = []
        is_windows = platform.system() == "Windows"
        for index in range(self._max_devices):
            capture = (
                cv2.VideoCapture(index, cv2.CAP_DSHOW)
                if is_windows
                else cv2.VideoCapture(index)
            )
            try:
                if capture.isOpened():
                    devices.append(CameraDevice(str(index), f"Camera {index + 1}"))
            finally:
                capture.release()
        return devices

    @staticmethod
    def _list_directshow_devices() -> list[str]:
        try:
            from pygrabber.dshow_graph import FilterGraph

            return [str(name).strip() for name in FilterGraph().get_input_devices()]
        except (ImportError, OSError, RuntimeError):
            return []

    @staticmethod
    def _named_devices(names: list[str]) -> list[CameraDevice]:
        totals: dict[str, int] = {}
        for name in names:
            normalized = name or "Unnamed camera"
            totals[normalized] = totals.get(normalized, 0) + 1

        seen: dict[str, int] = {}
        devices: list[CameraDevice] = []
        for index, name in enumerate(names):
            normalized = name or "Unnamed camera"
            seen[normalized] = seen.get(normalized, 0) + 1
            display_name = normalized
            if totals[normalized] > 1:
                display_name = f"{normalized} ({seen[normalized]})"
            devices.append(CameraDevice(str(index), display_name))
        return devices
