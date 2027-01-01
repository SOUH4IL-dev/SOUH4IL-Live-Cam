"""ONNX Face Restore/Enhance engine for INTERNAL DEVELOPMENT AND TESTING ONLY.

Supports:
- gfpgan-1024.onnx: [1, 3, 512, 512] -> [1, 3, 1024, 1024] (FACE_ENHANCE)
- GPEN-BFR-512.onnx: [1, 3, 512, 512] -> [1, 3, 512, 512] (FACE_RESTORE)
- GPEN-BFR-256.onnx: [1, 3, 256, 256] -> [1, 3, 256, 256] (FACE_RESTORE)

This adapter does NOT bundle model weights and does NOT grant commercial
redistribution rights. Model licensing remains strictly separate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .engine import EngineDescriptor, ProcessingEngine, ProcessingRequest
from .runtime import bootstrap_native_runtime

from enum import Enum

SUPPORTED_RESTORE_SIGNATURES: tuple[tuple[int, int], ...] = (
    (512, 1024),  # gfpgan-1024
    (512, 512),   # GPEN-BFR-512
    (256, 256),   # GPEN-BFR-256
)


class ProcessingMode(str, Enum):
    NONE = "none"
    SWAP_ONLY = "swap_only"
    ENHANCE_ONLY = "enhance_only"
    SWAP_THEN_ENHANCE = "swap_then_enhance"


def resolve_processing_mode(
    swap_engine: ProcessingEngine | None,
    enhance_engine: ProcessingEngine | None,
) -> ProcessingMode:
    """Resolve the explicit, independent processing mode without silent fallbacks."""
    has_swap = swap_engine is not None and swap_engine.descriptor.identifier != "none"
    has_enhance = enhance_engine is not None and enhance_engine.descriptor.identifier != "none"
    if has_swap and has_enhance:
        return ProcessingMode.SWAP_THEN_ENHANCE
    if has_swap:
        return ProcessingMode.SWAP_ONLY
    if has_enhance:
        return ProcessingMode.ENHANCE_ONLY
    return ProcessingMode.NONE


def _largest_face(faces: list[Any]) -> Any:
    return max(
        faces,
        key=lambda face: float(
            (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
        ),
    )


def build_feathered_mask(size: int, border_ratio: float = 0.08) -> Any:
    """Create a smooth [0, 1] float32 mask in aligned face space to avoid crop seams."""
    import cv2
    import numpy as np

    mask = np.zeros((size, size), dtype=np.float32)
    border = max(4, int(round(size * border_ratio)))
    mask[border : size - border, border : size - border] = 1.0
    ksize = max(11, int(round(size * 0.14)))
    if ksize % 2 == 0:
        ksize += 1
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=ksize * 0.35, sigmaY=ksize * 0.35)
    # Force exact zero along outer border so affine warp never draws a hard edge
    mask[:2, :] = 0.0
    mask[-2:, :] = 0.0
    mask[:, :2] = 0.0
    mask[:, -2:] = 0.0
    return mask


class OnnxFaceRestoreEngine:
    """Standalone ONNX Runtime engine for RGB [-1, 1] face restoration models."""

    def __init__(self, model_path: Path, prefer_cuda: bool = True) -> None:
        self._model_path = Path(model_path)
        self._prefer_cuda = prefer_cuda
        self._session: Any = None
        self._detector: Any = None
        self._detector_size: int = 0
        self._input_name: str = ""
        self._output_name: str = ""
        self._input_size: int = 0
        self._output_size: int = 0
        self._providers: list[str] = []
        self.descriptor = EngineDescriptor(
            identifier="onnx-face-restore-v1",
            display_name="ONNX Face Restore/Enhance (INTERNAL TESTING ONLY)",
            version="1",
            model_license=(
                "Third-party model; INTERNAL_TESTING_ONLY — "
                "non-commercial/unverified unless separately licensed"
            ),
            supports_cuda=True,
        )

    @property
    def active_providers(self) -> tuple[str, ...]:
        return tuple(self._providers)

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def output_size(self) -> int:
        return self._output_size

    def validate(self) -> list[str]:
        issues: list[str] = []
        if not self._model_path.is_file():
            issues.append(f"Model file not found: {self._model_path}")
        elif self._model_path.suffix.lower() != ".onnx":
            issues.append(f"Model file must be an ONNX model (.onnx): {self._model_path}")
        try:
            bootstrap_native_runtime()
            import cv2  # noqa: F401
            import numpy  # noqa: F401
            import onnxruntime as ort

            available = ort.get_available_providers()
            if self._prefer_cuda and "CUDAExecutionProvider" not in available:
                issues.append("CUDA requested but CUDAExecutionProvider is unavailable")
        except ImportError as error:
            issues.append(f"Missing runtime dependency: {error.name}")
        return issues

    def load(self) -> None:
        """Load the ONNX Runtime session and validate its tensor signature."""
        if self._session is not None:
            return
        issues = self.validate()
        if issues:
            raise RuntimeError("; ".join(issues))

        bootstrap_native_runtime()
        import onnxruntime as ort

        available = ort.get_available_providers()
        requested = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._prefer_cuda and "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(str(self._model_path), providers=requested)
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(
                f"Expected 1 input and 1 output for face restore model; "
                f"got {len(inputs)} input(s) and {len(outputs)} output(s)"
            )
        in_shape = tuple(inputs[0].shape)
        out_shape = tuple(outputs[0].shape)
        if len(in_shape) != 4 or len(out_shape) != 4:
            raise ValueError(
                f"Expected 4D NCHW tensors; got input={in_shape}, output={out_shape}"
            )
        if in_shape[0] != 1 or in_shape[1] != 3 or in_shape[2] != in_shape[3]:
            raise ValueError(f"Unsupported input tensor shape: {in_shape}")
        if out_shape[0] != 1 or out_shape[1] != 3 or out_shape[2] != out_shape[3]:
            raise ValueError(f"Unsupported output tensor shape: {out_shape}")
        in_size = int(in_shape[2])
        out_size = int(out_shape[2])
        if (in_size, out_size) not in SUPPORTED_RESTORE_SIGNATURES:
            raise ValueError(
                f"Unsupported restore resolution pair {in_size}->{out_size}; "
                f"supported={SUPPORTED_RESTORE_SIGNATURES}"
            )

        active = list(session.get_providers())
        if "CUDAExecutionProvider" in requested and "CUDAExecutionProvider" not in active:
            raise RuntimeError(
                "CUDA was requested but OnnxFaceRestoreEngine fell back before inference"
            )

        self._session = session
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        self._input_size = in_size
        self._output_size = out_size
        self._providers = active

    def _get_detector(self, detector_size: int) -> Any:
        if self._detector is not None and self._detector_size == detector_size:
            return self._detector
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
        self._detector = analysis
        self._detector_size = detector_size
        return analysis

    @staticmethod
    def preprocess_bgr(bgr_image: Any, input_size: int) -> Any:
        """Convert BGR uint8 HxWx3 image to normalized RGB float32 [1,3,S,S] in [-1, 1]."""
        import cv2
        import numpy as np

        if not isinstance(bgr_image, np.ndarray) or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image array (H, W, 3)")
        if bgr_image.size == 0:
            raise ValueError("Input image is empty")
        resized = cv2.resize(bgr_image, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb / 255.0 - 0.5) / 0.5
        chw = np.transpose(rgb, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32, copy=False)

    @staticmethod
    def postprocess_to_bgr(
        tensor: Any,
        target_size: tuple[int, int] | None = None,
    ) -> Any:
        """Convert RGB float32 [1,3,S,S] in [-1, 1] back to BGR uint8 HxWx3."""
        import cv2
        import numpy as np

        arr = np.asarray(tensor, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != 3:
            raise RuntimeError(f"Unexpected model output shape: {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("Face restore model produced non-finite (NaN/Inf) values")
        chw = np.clip(arr[0], -1.0, 1.0)
        rgb = ((np.transpose(chw, (1, 2, 0)) + 1.0) * 0.5 * 255.0).round().astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if target_size is not None and (bgr.shape[1], bgr.shape[0]) != target_size:
            bgr = cv2.resize(bgr, target_size, interpolation=cv2.INTER_AREA)
        return bgr

    def restore_array(self, bgr_image: Any, *, preserve_native_size: bool = False) -> Any:
        """Run restoration/enhancement on a single aligned BGR uint8 crop/image array."""
        import numpy as np

        self.load()
        if not isinstance(bgr_image, np.ndarray) or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image array (H, W, 3)")
        orig_h, orig_w = bgr_image.shape[:2]
        blob = self.preprocess_bgr(bgr_image, self._input_size)
        outputs = self._session.run([self._output_name], {self._input_name: blob})
        target_size = None if preserve_native_size else (orig_w, orig_h)
        return self.postprocess_to_bgr(outputs[0], target_size=target_size)

    def restore_faces(
        self,
        bgr_image: Any,
        *,
        detector_size: int = 640,
        many_faces: bool = True,
        blend_strength: float = 1.0,
        detector: Any = None,
    ) -> tuple[Any, int]:
        """Detect, align, restore, and softly paste back faces preserving image size.

        Returns `(result_bgr, faces_restored_count)`.
        """
        import cv2
        import numpy as np
        from insightface.utils.face_align import norm_crop2

        self.load()
        if not isinstance(bgr_image, np.ndarray) or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image array (H, W, 3)")
        if bgr_image.size == 0:
            raise ValueError("Input image is empty")
        strength = float(np.clip(blend_strength, 0.0, 1.0))
        if strength == 0.0:
            return bgr_image.copy(), 0

        analysis = detector if detector is not None else self._get_detector(detector_size)
        faces = analysis.get(bgr_image)
        if not faces:
            return bgr_image.copy(), 0

        selected = list(faces) if many_faces else [_largest_face(list(faces))]
        h, w = bgr_image.shape[:2]
        out = bgr_image.astype(np.float32)
        aligned_size = self._input_size
        base_mask = build_feathered_mask(aligned_size) * strength
        restored_count = 0

        for face in selected:
            kps = getattr(face, "kps", None)
            if kps is None or np.asarray(kps).shape != (5, 2):
                continue
            aligned_crop, matrix = norm_crop2(
                bgr_image, np.asarray(kps, dtype=np.float32), image_size=aligned_size
            )
            restored_crop = self.restore_array(aligned_crop, preserve_native_size=True)
            if (restored_crop.shape[1], restored_crop.shape[0]) != (aligned_size, aligned_size):
                restored_crop = cv2.resize(
                    restored_crop,
                    (aligned_size, aligned_size),
                    interpolation=cv2.INTER_AREA,
                )
            inv_matrix = cv2.invertAffineTransform(matrix)
            warped_face = cv2.warpAffine(
                restored_crop.astype(np.float32),
                inv_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0.0, 0.0, 0.0),
            )
            warped_mask = cv2.warpAffine(
                base_mask,
                inv_matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            alpha = np.clip(warped_mask, 0.0, 1.0)[..., None]
            out = alpha * warped_face + (1.0 - alpha) * out
            restored_count += 1

        return np.clip(np.round(out), 0, 255).astype(np.uint8), restored_count

    def process(self, request: ProcessingRequest) -> None:
        """Standalone image enhancement writing atomically to request.output."""
        import cv2

        if request.target.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}:
            raise NotImplementedError(
                "Standalone video face restoration is not enabled in internal testing mode"
            )
        target = cv2.imread(str(request.target), cv2.IMREAD_COLOR)
        if target is None:
            raise ValueError(f"Unreadable target image: {request.target}")
        result, _count = self.restore_faces(
            target,
            detector_size=request.detector_size,
            many_faces=request.many_faces,
        )

        request.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = request.output.with_name(f"{request.output.stem}.tmp{request.output.suffix}")
        try:
            if not cv2.imwrite(str(temporary), result):
                raise RuntimeError(f"Failed to write output image: {temporary}")
            temporary.replace(request.output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def release(self) -> None:
        """Release underlying ONNX Runtime session and detector references."""
        self._session = None
        self._detector = None
        self._detector_size = 0
        self._providers = []


class ChainedEnhanceEngine:
    """Runs a primary swap engine and optionally applies aligned FaceRestore post-pass."""

    def __init__(self, primary: ProcessingEngine, enhancer: OnnxFaceRestoreEngine) -> None:
        self._primary = primary
        self._enhancer = enhancer
        self.descriptor = EngineDescriptor(
            identifier=f"{primary.descriptor.identifier}+{enhancer.descriptor.identifier}",
            display_name=f"{primary.descriptor.display_name} + Enhance (INTERNAL TESTING)",
            version=primary.descriptor.version,
            model_license=f"{primary.descriptor.model_license} | {enhancer.descriptor.model_license}",
            supports_cuda=primary.descriptor.supports_cuda and enhancer.descriptor.supports_cuda,
        )

    def validate(self) -> list[str]:
        return [*self._primary.validate(), *self._enhancer.validate()]

    def process(self, request: ProcessingRequest) -> None:
        import cv2

        if request.target.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}:
            raise NotImplementedError(
                "Chained video swap+enhance is disabled in Phase F9 internal testing "
                "(requires dedicated per-frame worker/progress budget)"
            )
        self._primary.process(request)
        swapped = cv2.imread(str(request.output), cv2.IMREAD_COLOR)
        if swapped is None:
            raise RuntimeError(f"Failed to read intermediate output for enhancement: {request.output}")
        enhanced, _count = self._enhancer.restore_faces(
            swapped,
            detector_size=request.detector_size,
            many_faces=request.many_faces,
        )
        temporary = request.output.with_name(f"{request.output.stem}.enh.tmp{request.output.suffix}")
        try:
            if not cv2.imwrite(str(temporary), enhanced):
                raise RuntimeError(f"Failed to write enhanced output image: {temporary}")
            temporary.replace(request.output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
