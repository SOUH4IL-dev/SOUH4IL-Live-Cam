"""Stable processing contracts; no inference implementation is implied."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .domain import ReferencePose
from .runtime import bootstrap_native_runtime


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
    detector_size: int = 640
    many_faces: bool = False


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


class InsightFaceImageEngine:
    """Independent image adapter around the public InsightFace API.

    The adapter does not bundle model weights. The caller must supply a model
    path and remains responsible for its separate license.
    """

    def __init__(self, model_path: Path, prefer_cuda: bool = True) -> None:
        self._model_path = model_path
        self._prefer_cuda = prefer_cuda
        self._analysis = None
        self._swapper = None
        self._providers: list[str] = []
        self.descriptor = EngineDescriptor(
            identifier="insightface-image-v1",
            display_name="InsightFace compatibility engine (non-commercial model)",
            version="1",
            model_license="Third-party model; non-commercial unless separately licensed",
            supports_cuda=True,
        )

    @property
    def active_providers(self) -> tuple[str, ...]:
        return tuple(self._providers)

    def validate(self) -> list[str]:
        issues: list[str] = []
        if not self._model_path.is_file():
            issues.append(f"Model file not found: {self._model_path}")
        try:
            bootstrap_native_runtime()
            import insightface  # noqa: F401
            import onnxruntime as ort

            available = ort.get_available_providers()
            if self._prefer_cuda and "CUDAExecutionProvider" not in available:
                issues.append("CUDA requested but CUDAExecutionProvider is unavailable")
        except ImportError as error:
            issues.append(f"Missing runtime dependency: {error.name}")
        return issues

    def _load(self, detector_size: int) -> None:
        if self._analysis is not None and self._swapper is not None:
            return
        issues = self.validate()
        if issues:
            raise RuntimeError("; ".join(issues))

        bootstrap_native_runtime()
        import insightface
        import onnxruntime as ort

        available = ort.get_available_providers()
        requested = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._prefer_cuda and "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        analysis = insightface.app.FaceAnalysis(name="buffalo_l", providers=requested)
        analysis.prepare(
            ctx_id=0 if "CUDAExecutionProvider" in requested else -1,
            det_size=(detector_size, detector_size),
        )
        swapper = insightface.model_zoo.get_model(
            str(self._model_path), providers=requested
        )
        session = getattr(swapper, "session", None)
        self._providers = list(session.get_providers()) if session is not None else []
        if "CUDAExecutionProvider" in requested and "CUDAExecutionProvider" not in self._providers:
            raise RuntimeError("CUDA was requested but the swapper fell back before inference")
        self._analysis = analysis
        self._swapper = swapper

    @staticmethod
    def _largest_face(faces):
        return max(
            faces,
            key=lambda face: float(
                (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
            ),
        )

    def process(self, request: ProcessingRequest) -> None:
        import cv2

        self._load(request.detector_size)
        source = cv2.imread(str(request.source), cv2.IMREAD_COLOR)
        target = cv2.imread(str(request.target), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError(f"Unreadable source image: {request.source}")
        if target is None:
            raise ValueError(f"Unreadable target image: {request.target}")

        source_faces = self._analysis.get(source)
        target_faces = self._analysis.get(target)
        if not source_faces:
            raise ValueError("No face detected in the source image")
        if not target_faces:
            raise ValueError("No face detected in the target image")

        source_face = self._largest_face(source_faces)
        selected_targets = target_faces if request.many_faces else [self._largest_face(target_faces)]
        result = target.copy()
        for target_face in selected_targets:
            result = self._swapper.get(result, target_face, source_face, paste_back=True)

        request.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = request.output.with_name(f"{request.output.stem}.tmp{request.output.suffix}")
        if not cv2.imwrite(str(temporary), result):
            raise RuntimeError(f"Failed to write output image: {temporary}")
        temporary.replace(request.output)
