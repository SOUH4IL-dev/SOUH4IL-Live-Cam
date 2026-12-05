"""Dependency-free domain contracts for the desktop application."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class ReferencePose(str, Enum):
    FRONT = "front"
    LEFT_45 = "left_45"
    RIGHT_45 = "right_45"
    LEFT_PROFILE = "left_profile"
    RIGHT_PROFILE = "right_profile"


@dataclass(frozen=True, slots=True)
class CaptureProfile:
    width: int = 1280
    height: int = 720
    detector_size: int = 640

    def __post_init__(self) -> None:
        if self.width < 320 or self.height < 240:
            raise ValueError("Capture resolution is below the supported minimum")
        if self.detector_size not in {320, 640, 768, 960}:
            raise ValueError("Unsupported detector size")


@dataclass(slots=True)
class WorkspaceState:
    source_path: Path | None = None
    target_path: Path | None = None
    selected_camera_id: str | None = None
    capture_profile: CaptureProfile = CaptureProfile()
    reference_paths: dict[ReferencePose, Path] = field(default_factory=dict)

    @property
    def file_processing_ready(self) -> bool:
        return bool(
            self.source_path
            and self.source_path.is_file()
            and self.target_path
            and self.target_path.is_file()
        )

    def set_reference(self, pose: ReferencePose, path: Path) -> None:
        if not path.is_file():
            raise ValueError(f"Reference image does not exist: {path}")
        self.reference_paths[pose] = path
        if pose is ReferencePose.FRONT:
            self.source_path = path
