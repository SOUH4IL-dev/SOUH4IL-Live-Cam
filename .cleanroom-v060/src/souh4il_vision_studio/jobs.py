"""Background jobs that keep inference off the UI thread."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from .engine import ProcessingEngine, ProcessingRequest


class ProcessingJob(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, engine: ProcessingEngine, request: ProcessingRequest) -> None:
        super().__init__()
        self._engine = engine
        self._request = request

    def run(self) -> None:
        try:
            self._engine.process(self._request)
            self.succeeded.emit(str(self._request.output))
        except Exception as error:
            self.failed.emit(str(error))
