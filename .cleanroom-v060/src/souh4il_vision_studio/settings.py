"""Versioned, atomic local settings persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .domain import CaptureProfile

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class UserSettings:
    capture_profile: CaptureProfile = CaptureProfile()
    model_path: str | None = None
    prefer_cuda: bool = True
    enhance_model_path: str | None = None
    output_dir: str | None = None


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
            if not isinstance(payload, dict):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            if payload.get("schema_version") != SCHEMA_VERSION:
                return UserSettings(), "Unsupported settings version; defaults restored"
            capture = payload["capture"]
            if not isinstance(capture, dict):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            engine = payload.get("engine", {})
            if not isinstance(engine, dict):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            model_path = engine.get("model_path")
            if model_path is not None and not isinstance(model_path, str):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            enhance_model_path = engine.get("enhance_model_path")
            if enhance_model_path is not None and not isinstance(enhance_model_path, str):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            output_dir = engine.get("output_dir")
            if output_dir is not None and not isinstance(output_dir, str):
                return UserSettings(), "Settings were invalid; safe defaults restored"
            settings = UserSettings(
                CaptureProfile(
                    width=int(capture["width"]),
                    height=int(capture["height"]),
                    detector_size=int(capture["detector_size"]),
                ),
                model_path=model_path or None,
                prefer_cuda=bool(engine.get("prefer_cuda", True)),
                enhance_model_path=enhance_model_path or None,
                output_dir=output_dir or None,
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
                "enhance_model_path": settings.enhance_model_path,
                "output_dir": settings.output_dir,
            },
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(json.dumps(payload, indent=2, sort_keys=True))
            os.replace(temporary, self._path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
