"""Application composition root."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .services import OpenCVCameraCatalog
from .engine import InsightFaceImageEngine, NoEngine
from .restore_engine import OnnxFaceRestoreEngine
from .settings import SettingsStore
from .ui import APP_STYLE, MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Vision-Studio")
    app.setOrganizationName("SOUH4IL DEV")
    assets_dir = Path(__file__).resolve().parents[2] / "assets"
    icon_path = assets_dir / "vision-studio.ico"
    if not icon_path.is_file():
        icon_path = assets_dir / "souh4il-dev-mark-ice.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setStyleSheet(APP_STYLE)
    settings_store = SettingsStore.for_current_user()
    settings, _warning = settings_store.load()
    engine = (
        InsightFaceImageEngine(Path(settings.model_path), settings.prefer_cuda)
        if settings.model_path and Path(settings.model_path).is_file()
        else NoEngine()
    )
    enhance_engine = (
        OnnxFaceRestoreEngine(Path(settings.enhance_model_path), settings.prefer_cuda)
        if settings.enhance_model_path and Path(settings.enhance_model_path).is_file()
        else None
    )
    window = MainWindow(
        OpenCVCameraCatalog(),
        engine,
        settings_store,
        enhance_engine=enhance_engine,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
