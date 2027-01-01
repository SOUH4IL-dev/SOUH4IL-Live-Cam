"""Model adapters and runtime orchestration (Phase F5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..engine import InsightFaceImageEngine, ProcessingEngine
from ..restore_engine import OnnxFaceRestoreEngine
from ..runtime import bootstrap_native_runtime
from .manifest import ModelManifest, ModelTask


class AdapterNotFoundError(Exception):
    """Raised when no registered adapter supports a model manifest."""


class ModelAdapter(Protocol):
    @property
    def adapter_id(self) -> str: ...

    @property
    def supported_tasks(self) -> tuple[ModelTask, ...]: ...

    def can_handle(self, manifest: ModelManifest) -> bool: ...

    def create_engine(self, model_path: Path, prefer_cuda: bool) -> ProcessingEngine: ...


class FaceSwapAdapter:
    """Wraps the existing InsightFaceImageEngine for 128x128 face-swap manifests."""

    adapter_id = "insightface-image-v1"
    supported_tasks = (ModelTask.FACE_SWAP,)

    def can_handle(self, manifest: ModelManifest) -> bool:
        if not manifest.enabled or manifest.task is not ModelTask.FACE_SWAP:
            return False
        input_shapes = {spec.shape for spec in manifest.inputs}
        output_shapes = [spec.shape for spec in manifest.outputs]
        return (
            len(manifest.inputs) == 2
            and (1, 3, 128, 128) in input_shapes
            and (1, 512) in input_shapes
            and output_shapes == [(1, 3, 128, 128)]
        )

    def create_engine(self, model_path: Path, prefer_cuda: bool) -> ProcessingEngine:
        return InsightFaceImageEngine(model_path, prefer_cuda=prefer_cuda)


class FaceRestoreAdapter:
    """Wraps OnnxFaceRestoreEngine for GFPGAN-1024 and GPEN-BFR-512/256 (INTERNAL TESTING)."""

    adapter_id = "onnx-face-restore-v1"
    supported_tasks = (ModelTask.FACE_ENHANCE, ModelTask.FACE_RESTORE)

    def can_handle(self, manifest: ModelManifest) -> bool:
        if not manifest.enabled or manifest.task not in self.supported_tasks:
            return False
        input_shapes = {spec.shape for spec in manifest.inputs}
        output_shapes = [spec.shape for spec in manifest.outputs]
        if manifest.task is ModelTask.FACE_ENHANCE:
            return (
                len(manifest.inputs) == 1
                and manifest.inputs[0].shape == (1, 3, 512, 512)
                and output_shapes == [(1, 3, 1024, 1024)]
            )
        # FACE_RESTORE: 512->512 or 256->256 (opset-10 may expose extra initializer inputs)
        if len(manifest.inputs) == 1 and manifest.inputs[0].shape == (1, 3, 512, 512):
            return output_shapes == [(1, 3, 512, 512)]
        return (1, 3, 256, 256) in input_shapes and output_shapes == [(1, 3, 256, 256)]

    def create_engine(self, model_path: Path, prefer_cuda: bool) -> ProcessingEngine:
        return OnnxFaceRestoreEngine(model_path, prefer_cuda=prefer_cuda)


@dataclass(frozen=True, slots=True)
class RuntimeActivation:
    engine: ProcessingEngine
    adapter_id: str
    providers: tuple[str, ...]
    fallback_warning: str | None = None


class ModelRuntime:
    """Selects an explicit adapter and reports CUDA/CPU provider availability."""

    def __init__(self, adapters: tuple[ModelAdapter, ...] | None = None) -> None:
        self._adapters: tuple[ModelAdapter, ...] = (
            adapters
            if adapters is not None
            else (FaceSwapAdapter(), FaceRestoreAdapter())
        )

    @property
    def adapters(self) -> tuple[ModelAdapter, ...]:
        return self._adapters

    def find_adapter(self, manifest: ModelManifest) -> ModelAdapter | None:
        for adapter in self._adapters:
            if adapter.can_handle(manifest):
                return adapter
        return None

    @staticmethod
    def available_providers() -> tuple[str, ...]:
        try:
            bootstrap_native_runtime()
            import onnxruntime as ort

            return tuple(ort.get_available_providers())
        except Exception:
            return ("CPUExecutionProvider",)

    def activate(
        self,
        manifest: ModelManifest,
        model_path: Path,
        prefer_cuda: bool = True,
    ) -> RuntimeActivation:
        adapter = self.find_adapter(manifest)
        if adapter is None:
            raise AdapterNotFoundError(
                f"No compatible adapter for '{manifest.display_name}' (task={manifest.task.value})"
            )
        providers = self.available_providers()
        warning: str | None = None
        if prefer_cuda and "CUDAExecutionProvider" not in providers:
            warning = "CUDAExecutionProvider unavailable; runtime will fall back to CPU"
        engine = adapter.create_engine(model_path, prefer_cuda=prefer_cuda and warning is None)
        return RuntimeActivation(
            engine=engine,
            adapter_id=adapter.adapter_id,
            providers=providers,
            fallback_warning=warning,
        )
