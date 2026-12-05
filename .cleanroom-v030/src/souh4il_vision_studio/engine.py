"""Stable processing contracts; no inference implementation is implied."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .domain import ReferencePose


@dataclass(frozen=True, slots=True)
class EngineDescriptor:
    identifier: str
    display_name: str
    version: str
    model_license: str
    supports_cuda: bool


@dataclass(frozen=True, slots=True)
class ProcessingRequest:
    source: Path
    target: Path
    output: Path
    references: dict[ReferencePose, Path]


class ProcessingEngine(Protocol):
    @property
    def descriptor(self) -> EngineDescriptor: ...

    def validate(self) -> list[str]: ...

    def process(self, request: ProcessingRequest) -> None: ...


class NoEngine:
    """Explicit unavailable state used until a licensed engine is installed."""

    descriptor = EngineDescriptor(
        identifier="none",
        display_name="No processing engine installed",
        version="0",
        model_license="not-applicable",
        supports_cuda=False,
    )

    def validate(self) -> list[str]:
        return ["Install and configure a verified processing engine"]

    def process(self, request: ProcessingRequest) -> None:
        raise RuntimeError("No processing engine is installed")
