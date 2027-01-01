"""Lightweight rotating local diagnostic logging without secrets."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path

_LOGGER_NAME = "souh4il_vision_studio"
_CONFIGURED = False


def get_log_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return base / "SOUH4IL DEV" / "Vision Studio" / "logs" / "vision-studio.log"


def get_logger() -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger(_LOGGER_NAME)
    if _CONFIGURED:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        log_path = get_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_path,
            maxBytes=1_048_576,  # 1 MiB
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.addHandler(handler)
    except OSError:
        # Never crash the desktop app if the log directory is read-only (e.g. sandbox)
        logger.addHandler(logging.NullHandler())
    _CONFIGURED = True
    return logger
