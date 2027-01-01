"""Non-destructive face refinement, manual mask processing, and compositing (Phase F12).

All operations are pure functions that never mutate input images or source files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .engine import EngineDescriptor, ProcessingEngine, ProcessingRequest
from .restore_engine import OnnxFaceRestoreEngine, ProcessingMode, resolve_processing_mode

REFINEMENT_PRESETS: dict[str, dict[str, Any]] = {
    "natural": {
        "swap_blend_strength": 85,
        "sharpness": 10,
        "restore_strength": 70,
        "denoise": 10,
        "color_match_strength": 35,
    },
    "balanced": {
        "swap_blend_strength": 100,
        "sharpness": 20,
        "restore_strength": 85,
        "denoise": 15,
        "color_match_strength": 45,
    },
    "detailed": {
        "swap_blend_strength": 100,
        "sharpness": 45,
        "restore_strength": 100,
        "denoise": 5,
        "color_match_strength": 40,
    },
}


@dataclass(frozen=True, slots=True)
class RefinementSettings:
    """Validated user refinement parameters for image processing."""

    swap_blend_strength: int = 100  # 0..100%
    sharpness: int = 0              # 0..100 (0 = neutral, no sharpening)
    restore_strength: int = 100     # 0..100%
    denoise: int = 0                # 0..100 (0 = neutral, no denoise)
    color_match_strength: int = 0   # 0..100% (0 = off)
    preserve_original_mouth: bool = False
    mask_feather_px: int = 12       # 0..64 px
    mask_invert: bool = False
    preset: str = "custom"

    def __post_init__(self) -> None:
        for field_name, lo, hi in (
            ("swap_blend_strength", 0, 100),
            ("sharpness", 0, 100),
            ("restore_strength", 0, 100),
            ("denoise", 0, 100),
            ("color_match_strength", 0, 100),
            ("mask_feather_px", 0, 64),
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise ValueError(f"{field_name} must be an integer in [{lo}, {hi}], got {val!r}")
        if not isinstance(self.preserve_original_mouth, bool):
            raise ValueError("preserve_original_mouth must be a boolean")
        if not isinstance(self.mask_invert, bool):
            raise ValueError("mask_invert must be a boolean")


@dataclass(frozen=True, slots=True)
class MaskStats:
    width: int
    height: int
    coverage_ratio: float
    is_empty: bool
    is_full: bool


def validate_mask(mask: np.ndarray, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Validate and normalize a single-channel mask to float32 in [0.0, 1.0]."""
    if not isinstance(mask, np.ndarray) or mask.ndim not in (2, 3):
        raise ValueError("Mask must be a 2D (H, W) or single-channel 3D numpy array")
    if mask.ndim == 3:
        if mask.shape[2] == 1:
            arr = mask[:, :, 0]
        else:
            raise ValueError(f"Expected single-channel mask, got shape {mask.shape}")
    else:
        arr = mask
    if arr.size == 0:
        raise ValueError("Mask is empty (0 pixels)")
    if expected_shape is not None and (arr.shape[0], arr.shape[1]) != expected_shape:
        raise ValueError(
            f"Mask dimensions {(arr.shape[1], arr.shape[0])} do not match "
            f"image dimensions {(expected_shape[1], expected_shape[0])}"
        )
    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32)
        if not np.all(np.isfinite(out)):
            raise ValueError("Mask contains non-finite (NaN/Inf) values")
        if float(out.max()) > 1.0:
            out = out / 255.0
    return np.clip(out, 0.0, 1.0)


def inspect_mask(mask: np.ndarray) -> MaskStats:
    norm = validate_mask(mask)
    h, w = norm.shape
    cov = float(np.mean(norm > 0.01))
    return MaskStats(
        width=w,
        height=h,
        coverage_ratio=cov,
        is_empty=bool(np.max(norm) <= 1e-4),
        is_full=bool(np.min(norm) >= 0.999),
    )


def refine_mask(
    mask: np.ndarray,
    *,
    feather_px: int = 12,
    invert: bool = False,
    dilate_px: int = 0,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Apply optional morphology, Gaussian feathering, and inversion to a mask."""
    norm = validate_mask(mask, expected_shape=expected_shape)
    if dilate_px != 0:
        radius = abs(int(dilate_px))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        if dilate_px > 0:
            norm = cv2.dilate(norm, k, iterations=1)
        else:
            norm = cv2.erode(norm, k, iterations=1)
    if feather_px > 0:
        ksize = max(3, int(feather_px) * 2 + 1)
        norm = cv2.GaussianBlur(norm, (ksize, ksize), sigmaX=max(0.5, feather_px * 0.5))
    if invert:
        norm = 1.0 - norm
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def save_mask_png(mask: np.ndarray, path: Path) -> None:
    """Save a validated mask as a lossless 8-bit grayscale sidecar PNG."""
    norm = validate_mask(mask)
    u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    try:
        if not cv2.imwrite(str(tmp), u8):
            raise RuntimeError(f"Failed to write mask PNG: {tmp}")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_mask_png(path: Path, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Load and validate a grayscale sidecar mask PNG."""
    if not path.is_file():
        raise FileNotFoundError(f"Mask file not found: {path}")
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Corrupted or unreadable mask image: {path}")
    return validate_mask(raw, expected_shape=expected_shape)


def apply_blend_with_mask(
    original: np.ndarray,
    processed: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    blend_strength: int = 100,
) -> np.ndarray:
    """Alpha composite `original * (1 - alpha) + processed * alpha`.

    Preserves exact input dimensions, color channels (RGB/BGR/RGBA/BGRA), and dtype.
    """
    if original.shape != processed.shape:
        raise ValueError(
            f"Image dimension mismatch for blending: original={original.shape}, processed={processed.shape}"
        )
    if not isinstance(blend_strength, int) or isinstance(blend_strength, bool) or not (0 <= blend_strength <= 100):
        raise ValueError(f"blend_strength must be an int in [0, 100], got {blend_strength!r}")
    if blend_strength == 0:
        return original.copy()

    strength = float(blend_strength) / 100.0
    h, w = original.shape[:2]
    if mask is None:
        alpha = np.full((h, w), strength, dtype=np.float32)
    else:
        norm = validate_mask(mask, expected_shape=(h, w))
        alpha = norm * strength

    orig_f = original.astype(np.float32)
    proc_f = processed.astype(np.float32)
    if original.ndim == 3:
        if original.shape[2] == 4:
            # Blend RGB/BGR channels while preserving original alpha channel
            alpha_3 = alpha[..., None]
            out = orig_f.copy()
            out[..., :3] = orig_f[..., :3] * (1.0 - alpha_3) + proc_f[..., :3] * alpha_3
        else:
            alpha_3 = alpha[..., None]
            out = orig_f * (1.0 - alpha_3) + proc_f * alpha_3
    else:
        out = orig_f * (1.0 - alpha) + proc_f * alpha
    return np.clip(np.round(out), 0, 255).astype(original.dtype)


def apply_sharpness(image: np.ndarray, amount: int) -> np.ndarray:
    """Controlled unsharp masking (0 = exact no-op copy, safe halo clamping)."""
    if not isinstance(amount, int) or isinstance(amount, bool) or not (0 <= amount <= 100):
        raise ValueError(f"sharpness amount must be an int in [0, 100], got {amount!r}")
    if amount == 0:
        return image.copy()

    strength = (amount / 100.0) * 1.4  # conservative ceiling to limit halos
    if image.ndim == 3 and image.shape[2] == 4:
        rgb = image[..., :3].astype(np.float32)
        blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.2)
        diff = np.clip(rgb - blurred, -35.0, 35.0)
        out = image.copy()
        out[..., :3] = np.clip(np.round(rgb + diff * strength), 0, 255).astype(image.dtype)
        return out

    work = image.astype(np.float32)
    blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=1.2)
    diff = np.clip(work - blurred, -35.0, 35.0)
    return np.clip(np.round(work + diff * strength), 0, 255).astype(image.dtype)


def apply_denoise(image: np.ndarray, amount: int) -> np.ndarray:
    """Edge-preserving bilateral denoise (0 = exact no-op copy)."""
    if not isinstance(amount, int) or isinstance(amount, bool) or not (0 <= amount <= 100):
        raise ValueError(f"denoise amount must be an int in [0, 100], got {amount!r}")
    if amount == 0:
        return image.copy()
    sigma = 10.0 + (amount / 100.0) * 45.0
    if image.ndim == 3 and image.shape[2] == 4:
        out = image.copy()
        out[..., :3] = cv2.bilateralFilter(image[..., :3], d=5, sigmaColor=sigma, sigmaSpace=sigma * 0.6)
        return out
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3):
        return cv2.bilateralFilter(image, d=5, sigmaColor=sigma, sigmaSpace=sigma * 0.6)
    return image.copy()


def apply_color_match(
    source_bgr: np.ndarray,
    target_bgr: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    strength: int = 0,
) -> np.ndarray:
    """Conservative local mean/std lighting match inside active mask region only."""
    if source_bgr.shape != target_bgr.shape:
        raise ValueError("source_bgr and target_bgr must have identical shapes")
    if not isinstance(strength, int) or isinstance(strength, bool) or not (0 <= strength <= 100):
        raise ValueError(f"color_match strength must be an int in [0, 100], got {strength!r}")
    if strength == 0 or source_bgr.ndim != 3 or source_bgr.shape[2] < 3:
        return source_bgr.copy()

    h, w = source_bgr.shape[:2]
    if mask is not None:
        norm = validate_mask(mask, expected_shape=(h, w))
        active = norm > 0.05
    else:
        # Restrict automatic transfer to pixels that actually changed during swap
        diff_map = np.mean(
            np.abs(source_bgr[..., :3].astype(np.float32) - target_bgr[..., :3].astype(np.float32)),
            axis=2,
        )
        active = diff_map > 2.0
        norm = np.clip((diff_map - 1.0) / 8.0, 0.0, 1.0).astype(np.float32)

    if int(np.count_nonzero(active)) < 16:
        return source_bgr.copy()

    s_f = source_bgr[..., :3].astype(np.float32)
    t_f = target_bgr[..., :3].astype(np.float32)
    matched = s_f.copy()
    for ch in range(3):
        s_vals = s_f[:, :, ch][active]
        t_vals = t_f[:, :, ch][active]
        s_mean, s_std = float(np.mean(s_vals)), max(float(np.std(s_vals)), 1.0)
        t_mean, t_std = float(np.mean(t_vals)), max(float(np.std(t_vals)), 1.0)
        gain = float(np.clip(t_std / s_std, 0.75, 1.35))
        matched[:, :, ch] = (s_f[:, :, ch] - s_mean) * gain + t_mean

    alpha = (norm * (strength / 100.0))[..., None]
    out = source_bgr.copy()
    out[..., :3] = np.clip(np.round(s_f * (1.0 - alpha) + matched * alpha), 0, 255).astype(
        source_bgr.dtype
    )
    return out


class RefinedProcessingEngine:
    """Deterministic Phase F12 image processing pipeline preserving all 4 modes.

    Order:
      1. Load & validate target image.
      2. Execute Face Swap (if selected).
      3. Apply Swap Blend Strength, local Color Match, and optional Manual Mouth Mask preservation.
      4. Execute Face Enhancement (if selected) with Restore Strength blending.
      5. Apply optional Denoise and controlled Sharpness.
      6. Atomic write to request.output (never touches source image).
    """

    def __init__(
        self,
        swap_engine: ProcessingEngine | None,
        enhance_engine: OnnxFaceRestoreEngine | None,
        refinement: RefinementSettings,
        manual_mouth_mask: np.ndarray | None = None,
    ) -> None:
        self._swap_engine = swap_engine
        self._enhance_engine = enhance_engine
        self._refinement = refinement
        self._manual_mouth_mask = manual_mouth_mask
        self._mode = resolve_processing_mode(swap_engine, enhance_engine)
        self.descriptor = EngineDescriptor(
            identifier=f"refined-{self._mode.value}-v1",
            display_name=f"Refined pipeline ({self._mode.value}, INTERNAL TESTING ONLY)",
            version="1",
            model_license="Third-party models; INTERNAL_TESTING_ONLY",
            supports_cuda=True,
        )

    @property
    def mode(self) -> ProcessingMode:
        return self._mode

    def validate(self) -> list[str]:
        issues: list[str] = []
        if self._mode is ProcessingMode.NONE:
            issues.append("No processing model selected")
        if self._swap_engine is not None and self._swap_engine.descriptor.identifier != "none":
            issues.extend(self._swap_engine.validate())
        if self._enhance_engine is not None:
            issues.extend(self._enhance_engine.validate())
        if self._refinement.preserve_original_mouth:
            if self._manual_mouth_mask is None:
                issues.append("Preserve Original Mouth is enabled, but no manual mouth mask is drawn")
            elif inspect_mask(self._manual_mouth_mask).is_empty:
                issues.append("Preserve Original Mouth is enabled, but the manual mouth mask is empty")
        return issues

    def process(self, request: ProcessingRequest) -> None:
        if request.target.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi"}:
            raise NotImplementedError(
                "Image refinement pipeline is disabled for video files in Phase F12"
            )
        if request.output.resolve() == request.target.resolve():
            raise ValueError("Refusing to overwrite the original target image")

        original = cv2.imread(str(request.target), cv2.IMREAD_COLOR)
        if original is None:
            raise ValueError(f"Unreadable target image: {request.target}")
        h, w = original.shape[:2]

        if self._mode is ProcessingMode.NONE:
            raise RuntimeError("No processing model selected")

        current = original.copy()
        request.output.parent.mkdir(parents=True, exist_ok=True)
        temp_swap = request.output.with_name(f"{request.output.stem}.swap.tmp{request.output.suffix}")

        try:
            # Stage 1–3: Face Swap + Blend + Color Match + Manual Mouth Mask
            if self._mode in {ProcessingMode.SWAP_ONLY, ProcessingMode.SWAP_THEN_ENHANCE}:
                assert self._swap_engine is not None
                swap_req = ProcessingRequest(
                    source=request.source,
                    target=request.target,
                    output=temp_swap,
                    references=request.references,
                    detector_size=request.detector_size,
                    many_faces=request.many_faces,
                    keep_audio=False,
                )
                self._swap_engine.process(swap_req)
                swapped = cv2.imread(str(temp_swap), cv2.IMREAD_COLOR)
                if swapped is None or swapped.shape != original.shape:
                    raise RuntimeError("Face Swap produced invalid output image")

                if self._refinement.color_match_strength > 0:
                    swapped = apply_color_match(
                        swapped, original, strength=self._refinement.color_match_strength
                    )

                current = apply_blend_with_mask(
                    original, swapped, blend_strength=self._refinement.swap_blend_strength
                )

                if self._refinement.preserve_original_mouth and self._manual_mouth_mask is not None:
                    mouth_alpha = refine_mask(
                        self._manual_mouth_mask,
                        feather_px=self._refinement.mask_feather_px,
                        invert=self._refinement.mask_invert,
                        expected_shape=(h, w),
                    )
                    # Painted mouth region (alpha=1) restores ORIGINAL mouth pixels
                    current = apply_blend_with_mask(
                        current, original, mask=mouth_alpha, blend_strength=100
                    )

            # Stage 4: Face Enhancement with Restore Strength blending
            if self._mode in {ProcessingMode.ENHANCE_ONLY, ProcessingMode.SWAP_THEN_ENHANCE}:
                assert self._enhance_engine is not None
                enhanced, _count = self._enhance_engine.restore_faces(
                    current,
                    detector_size=request.detector_size,
                    many_faces=request.many_faces,
                )
                current = apply_blend_with_mask(
                    current, enhanced, blend_strength=self._refinement.restore_strength
                )

            # Stage 5: Optional Denoise + Controlled Sharpness
            if self._refinement.denoise > 0:
                current = apply_denoise(current, self._refinement.denoise)
            if self._refinement.sharpness > 0:
                current = apply_sharpness(current, self._refinement.sharpness)

            # Stage 6: Atomic write
            temp_final = request.output.with_name(f"{request.output.stem}.tmp{request.output.suffix}")
            try:
                if not cv2.imwrite(str(temp_final), current):
                    raise RuntimeError(f"Failed to write output image: {temp_final}")
                temp_final.replace(request.output)
            except Exception:
                temp_final.unlink(missing_ok=True)
                raise
        finally:
            temp_swap.unlink(missing_ok=True)
