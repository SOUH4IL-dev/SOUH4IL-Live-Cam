"""Stable processing contracts; no inference implementation is implied."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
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
    keep_audio: bool = True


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
        self._prepared_source = None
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
        elif self._model_path.suffix.lower() != ".onnx":
            issues.append(f"Model file must be an ONNX model (.onnx): {self._model_path}")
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

        source = cv2.imread(str(request.source), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError(f"Unreadable source image: {request.source}")
        self.prepare_source_array(source, request.detector_size)
        if request.target.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}:
            self._process_video(request)
            return

        target = cv2.imread(str(request.target), cv2.IMREAD_COLOR)
        if target is None:
            raise ValueError(f"Unreadable target image: {request.target}")
        result = self.process_frame(target, request.many_faces)

        request.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = request.output.with_name(f"{request.output.stem}.tmp{request.output.suffix}")
        try:
            if not cv2.imwrite(str(temporary), result):
                raise RuntimeError(f"Failed to write output image: {temporary}")
            temporary.replace(request.output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def prepare_source(self, source_path: Path, detector_size: int) -> None:
        import cv2

        source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError(f"Unreadable source image: {source_path}")
        self.prepare_source_array(source, detector_size)

    def prepare_source_array(self, source, detector_size: int) -> None:
        self._load(detector_size)
        faces = self._analysis.get(source)
        if not faces:
            raise ValueError("No face detected in the source image")
        self._prepared_source = self._largest_face(faces)

    def process_frame(self, frame, many_faces: bool = False):
        if self._prepared_source is None:
            raise RuntimeError("Source identity has not been prepared")
        target_faces = self._analysis.get(frame)
        if not target_faces:
            return frame.copy()
        selected = target_faces if many_faces else [self._largest_face(target_faces)]
        result = frame.copy()
        for target_face in selected:
            result = self._swapper.get(
                result,
                target_face,
                self._prepared_source,
                paste_back=True,
            )
        return result

    def _process_video(self, request: ProcessingRequest) -> None:
        import cv2

        capture = cv2.VideoCapture(str(request.target))
        if not capture.isOpened():
            raise ValueError(f"Unreadable target video: {request.target}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Target video reported invalid dimensions")

        request.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="s4l-video-", dir=str(request.output.parent)
        ) as directory:
            silent = Path(directory) / "processed-silent.mp4"
            writer = cv2.VideoWriter(
                str(silent),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                capture.release()
                raise RuntimeError("Unable to initialize the video encoder")
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    writer.write(self.process_frame(frame, request.many_faces))
            finally:
                capture.release()
                writer.release()

            temporary = request.output.with_name(
                f"{request.output.stem}.tmp{request.output.suffix}"
            )
            try:
                if request.keep_audio:
                    ffmpeg = shutil.which("ffmpeg")
                    if ffmpeg is None:
                        raise RuntimeError("FFmpeg is required to preserve video audio")
                    command = [
                        ffmpeg,
                        "-y",
                        "-i",
                        str(silent),
                        "-i",
                        str(request.target),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a?",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-shortest",
                        str(temporary),
                    ]
                    completed = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=300,
                        check=False,
                    )
                    if completed.returncode != 0:
                        raise RuntimeError(
                            "FFmpeg audio mux failed: " + completed.stderr[-1000:]
                        )
                else:
                    shutil.copyfile(silent, temporary)
                temporary.replace(request.output)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
