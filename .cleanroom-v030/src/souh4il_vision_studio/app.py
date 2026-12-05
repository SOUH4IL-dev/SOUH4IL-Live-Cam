"""Application composition root."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .services import OpenCVCameraCatalog
from .engine import NoEngine
from .settings import SettingsStore
from .ui import APP_STYLE, MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SOUH4IL Vision Studio")
    app.setOrganizationName("SOUH4IL DEV")
    icon_path = Path(__file__).resolve().parents[2] / "assets" / "souh4il-dev-mark-ice.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setStyleSheet(APP_STYLE)
    window = MainWindow(
        OpenCVCameraCatalog(),
        NoEngine(),
        SettingsStore.for_current_user(),
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
