"""Background jobs that keep inference off the UI thread."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from .engine import ProcessingEngine, ProcessingRequest
from .logging_utils import get_logger


class ProcessingJob(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, engine: ProcessingEngine, request: ProcessingRequest) -> None:
        super().__init__()
        self._engine = engine
        self._request = request

    def run(self) -> None:
        logger = get_logger()
        logger.info(
            "Starting job engine=%s target=%s output=%s many_faces=%s",
            self._engine.descriptor.identifier,
            self._request.target.name,
            self._request.output.name,
            self._request.many_faces,
        )
        try:
            self._engine.process(self._request)
            logger.info("Job succeeded output=%s", self._request.output.name)
            self.succeeded.emit(str(self._request.output))
        except Exception as error:
            logger.error("Job failed: %s: %s", type(error).__name__, error)
            self.failed.emit(str(error))
