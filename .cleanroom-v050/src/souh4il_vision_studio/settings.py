"""Versioned, atomic local settings persistence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .domain import CaptureProfile

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class UserSettings:
    capture_profile: CaptureProfile = CaptureProfile()
    model_path: str | None = None
    prefer_cuda: bool = True


class SettingsStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    @classmethod
    def for_current_user(cls) -> "SettingsStore":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        return cls(base / "SOUH4IL DEV" / "Vision Studio" / "settings.json")

    def load(self) -> tuple[UserSettings, str | None]:
        if not self._path.exists():
            return UserSettings(), None
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION:
                return UserSettings(), "Unsupported settings version; defaults restored"
            capture = payload["capture"]
            settings = UserSettings(
                CaptureProfile(
                    width=int(capture["width"]),
                    height=int(capture["height"]),
                    detector_size=int(capture["detector_size"]),
                ),
                model_path=payload.get("engine", {}).get("model_path"),
                prefer_cuda=bool(payload.get("engine", {}).get("prefer_cuda", True)),
            )
            return settings, None
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return UserSettings(), "Settings were invalid; safe defaults restored"

    def save(self, settings: UserSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "capture": {
                "width": settings.capture_profile.width,
                "height": settings.capture_profile.height,
                "detector_size": settings.capture_profile.detector_size,
            },
            "engine": {
                "model_path": settings.model_path,
                "prefer_cuda": settings.prefer_cuda,
            },
        }
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, self._path)
