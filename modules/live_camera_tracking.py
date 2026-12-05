"""Low-latency tracking and occlusion helpers for the Live Camera path only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


def _face_geometry(face: Any) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    if face is None:
        return None
    try:
        bbox = np.asarray(face.bbox, dtype=np.float32).reshape(4)
        kps = np.asarray(face.kps, dtype=np.float32).reshape(5, 2)
        score = float(getattr(face, "det_score", 0.0))
    except (AttributeError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(bbox)) or not np.all(np.isfinite(kps)):
        return None
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None
    return bbox, kps, score


@dataclass
class TrackedFace:
    face: Any
    strength: float
    yaw: float
    quality: float


_REFERENCE_YAWS = {
    "left_profile": -70.0,
    "left_45": -35.0,
    "front": 0.0,
    "right_45": 35.0,
    "right_profile": 70.0,
}


def select_pose_reference(
    source_faces: Dict[str, Any], current_key: str, yaw: float
) -> Tuple[Any, str, float]:
    """Choose an actually available reference and its supported pose coverage."""
    available = {key: face for key, face in source_faces.items() if face is not None}
    if not available:
        return None, "none", 0.0

    best_key = min(
        available,
        key=lambda key: abs(float(yaw) - _REFERENCE_YAWS.get(key, 0.0)),
    )
    # Eight degrees of hysteresis prevents reference chatter at view boundaries.
    if current_key in available:
        current_error = abs(float(yaw) - _REFERENCE_YAWS.get(current_key, 0.0))
        best_error = abs(float(yaw) - _REFERENCE_YAWS.get(best_key, 0.0))
        if current_error <= best_error + 8.0:
            best_key = current_key

    support_error = abs(float(yaw) - _REFERENCE_YAWS.get(best_key, 0.0))
    if best_key == "front":
        # A frontal source remains usable through normal turns. Only sharp
        # profiles fade, and the tracker quality still gates the final result.
        coverage = float(np.clip((82.0 - support_error) / 30.0, 0.0, 1.0))
    else:
        coverage = float(np.clip((62.0 - support_error) / 24.0, 0.0, 1.0))
    return available[best_key], best_key, coverage


class LiveFaceTracker:
    """Smooth current detections without ever substituting an old face."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._bbox: Optional[np.ndarray] = None
        self._kps: Optional[np.ndarray] = None
        self._strength = 0.0

    def update(self, detection: Any) -> Optional[TrackedFace]:
        geometry = _face_geometry(detection)
        if geometry is None:
            self.reset()
            return None

        bbox, kps, score = geometry
        face_width = max(float(bbox[2] - bbox[0]), 1.0)
        first_detection = self._kps is None or self._bbox is None
        if first_detection:
            smoothed_kps, smoothed_bbox = kps, bbox
        else:
            motion = float(np.mean(np.linalg.norm(kps - self._kps, axis=1)) / face_width)
            # Slow motion gets useful stabilization; fast turns favor the current
            # detection to avoid the visible lag caused by a fixed EMA.
            alpha = float(np.clip(0.42 + motion * 5.0, 0.42, 0.90))
            smoothed_kps = self._kps * (1.0 - alpha) + kps * alpha
            smoothed_bbox = self._bbox * (1.0 - alpha) + bbox * alpha

        eye_mid = (smoothed_kps[0] + smoothed_kps[1]) * 0.5
        eye_span = max(float(np.linalg.norm(smoothed_kps[1] - smoothed_kps[0])), 1.0)
        yaw = float(np.clip((smoothed_kps[2, 0] - eye_mid[0]) / eye_span * 100.0, -90.0, 90.0))
        landmark_quality = float(np.clip(eye_span / (face_width * 0.22), 0.0, 1.0))
        detector_quality = float(np.clip((score - 0.35) / 0.45, 0.0, 1.0))
        quality = min(landmark_quality, detector_quality)
        # Normal turns remain fully swapped. Only sharp profiles fade using the
        # current frame; reference coverage applies a second, independent gate.
        pose_strength = float(np.clip((82.0 - abs(yaw)) / 24.0, 0.0, 1.0))
        target_strength = quality * pose_strength
        if first_detection:
            self._strength = target_strength
        else:
            rate = 0.70 if target_strength < self._strength else 0.38
            self._strength += rate * (target_strength - self._strength)

        self._bbox, self._kps = smoothed_bbox, smoothed_kps
        # InsightFace ``Face`` is a dict-like object whose custom state cannot
        # be shallow-copied on Python 3.14. Each detector call creates a fresh
        # object, so updating this current-frame instance is safe and avoids
        # ever retaining/replaying an older Face object.
        detection.bbox = smoothed_bbox.copy()
        detection.kps = smoothed_kps.copy()
        return TrackedFace(
            detection, float(np.clip(self._strength, 0.0, 1.0)), yaw, quality
        )


class LiveHandOcclusionMask:
    """Detect new foreground inside a tracked face after motion compensation.

    This deliberately has no image/video-file integration. It compares adjacent
    original camera frames after aligning them by the five face landmarks, then
    keeps plausible entering foreground for a short hysteresis window.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous_gray: Optional[np.ndarray] = None
        self._previous_color: Optional[np.ndarray] = None
        self._previous_kps: Optional[np.ndarray] = None
        self._held_mask: Optional[np.ndarray] = None
        self._held_color: Optional[np.ndarray] = None
        self._under_color: Optional[np.ndarray] = None

    def compute(self, frame: np.ndarray, face: Any) -> np.ndarray:
        height, width = frame.shape[:2]
        empty = np.zeros((height, width), dtype=np.uint8)
        geometry = _face_geometry(face)
        if geometry is None:
            self.reset()
            return empty
        bbox, kps, _score = geometry
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is None or self._previous_kps is None:
            self._previous_gray, self._previous_kps = gray, kps.copy()
            self._previous_color = frame.astype(np.float32)
            self._held_mask = empty
            self._held_color = frame.astype(np.float32)
            self._under_color = frame.astype(np.float32)
            return empty

        matrix, _ = cv2.estimateAffinePartial2D(
            self._previous_kps, kps, method=cv2.LMEDS
        )
        if matrix is None:
            aligned = self._previous_gray
            aligned_color = self._previous_color
        else:
            aligned = cv2.warpAffine(
                self._previous_gray, matrix, (width, height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            aligned_color = cv2.warpAffine(
                self._previous_color, matrix, (width, height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            # Keep the temporal mask in the same current-frame coordinates as
            # the landmarks. This avoids a one-frame trail during head turns.
            if self._held_mask is not None:
                self._held_mask = cv2.warpAffine(
                    self._held_mask, matrix, (width, height),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                )
            if self._held_color is not None:
                self._held_color = cv2.warpAffine(
                    self._held_color, matrix, (width, height),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
            if self._under_color is not None:
                self._under_color = cv2.warpAffine(
                    self._under_color, matrix, (width, height),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
        diff = cv2.absdiff(gray, aligned)

        x1, y1, x2, y2 = bbox
        fw, fh = x2 - x1, y2 - y1
        # The live edit envelope intentionally extends beyond the InsightFace
        # bbox: scalp/hair, temples and the lower jaw are valid future edit
        # regions and must never paint over a real entering hand.
        x1 = max(0, int(x1 - fw * 0.32)); x2 = min(width, int(x2 + fw * 0.32))
        y1 = max(0, int(y1 - fh * 0.72)); y2 = min(height, int(y2 + fh * 0.30))
        face_region = np.zeros_like(empty)
        center = ((x1 + x2) // 2, int(y1 + (y2 - y1) * 0.54))
        axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
        cv2.ellipse(face_region, center, axes, 0, 0, 360, 255, -1)

        # A single finger over an eye can have low contrast, especially under
        # red lighting. Use a slightly lower motion threshold, then rely on
        # geometry/component filtering to suppress face-texture noise.
        candidate = np.where((diff >= 16) & (face_region > 0), 255, 0).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        filtered = np.zeros_like(candidate)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
        face_area = max(1, int(np.count_nonzero(face_region)))
        min_area = max(8, int(face_area * 0.0012))
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area or area > face_area * 0.78:
                continue
            component = labels == label
            bx = int(stats[label, cv2.CC_STAT_LEFT]); by = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH]); bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            touches_edge = bx <= x1 + 3 or by <= y1 + 3 or bx + bw >= x2 - 3 or by + bh >= y2 - 3
            elongated = max(bw, bh) / max(1, min(bw, bh)) >= 1.35
            if touches_edge or elongated or area >= face_area * 0.018:
                filtered[component] = 255

        current_color = frame.astype(np.float32)
        if (self._held_mask is None or self._held_mask.shape != filtered.shape
                or self._held_color is None or self._held_color.shape != frame.shape
                or self._under_color is None or self._under_color.shape != frame.shape):
            self._held_mask = filtered
            self._held_color = current_color.copy()
            self._under_color = aligned_color.copy()
        else:
            # Motion difference vanishes when a finger pauses over the eye.
            # Retain pixels whose current appearance still matches the
            # entering object, but clear them quickly when the hand leaves.
            held_delta = np.mean(np.abs(current_color - self._held_color), axis=2)
            under_delta = np.mean(np.abs(current_color - self._under_color), axis=2)
            appearance_matches = (held_delta <= 14.0) | (held_delta + 5.0 < under_delta)
            existing = self._held_mask.astype(np.int16)
            decay = np.where(appearance_matches, 18, 112)
            decayed = np.clip(existing - decay, 0, 255).astype(np.uint8)
            # A reverse edge on removal must not be mistaken for a new hand at
            # the old location. New locations and matching moving pixels are
            # still accepted, so a finger can continue crossing the face.
            refresh = (filtered > 0) & ((self._held_mask < 64) | appearance_matches)
            self._held_mask = np.maximum(decayed, np.where(refresh, 255, 0).astype(np.uint8))
            update = refresh[:, :, None]
            self._held_color = np.where(update, current_color, self._held_color)
            self._under_color = np.where(update, aligned_color, self._under_color)
        result = cv2.GaussianBlur(self._held_mask, (7, 7), 1.4)
        result = cv2.bitwise_and(result, face_region)
        self._previous_gray, self._previous_color = gray, current_color
        self._previous_kps = kps.copy()
        return result


def composite_original(frame: np.ndarray, original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask is None or not np.any(mask):
        return frame
    alpha = mask.astype(np.float32)[:, :, None] * (1.0 / 255.0)
    return np.clip(frame * (1.0 - alpha) + original * alpha, 0, 255).astype(np.uint8)


def stabilize_eye_regions(
    processed: np.ndarray,
    original: np.ndarray,
    face: Any,
    hand_mask: np.ndarray,
    yaw: float,
    quality: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Locally restore current-frame eyes when alignment is not trustworthy.

    A nearby hand restores the whole visible eye geometry with a feathered
    boundary, while the final hand composite still restores exact hand pixels.
    Sharp-profile/low-quality tracking uses the same local fallback instead of
    letting a warped synthetic eye remain visible.
    """
    geometry = _face_geometry(face)
    empty = np.zeros(original.shape[:2], dtype=np.uint8)
    if geometry is None:
        return processed, empty
    _bbox, kps, _score = geometry
    eye_span = max(float(np.linalg.norm(kps[1] - kps[0])), 1.0)
    radius_x = max(5, int(eye_span * 0.42))
    radius_y = max(4, int(eye_span * 0.26))
    proximity = cv2.dilate(
        hand_mask,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max(3, (int(eye_span * 0.34) | 1)),) * 2,
        ),
    ) if hand_mask is not None and np.any(hand_mask) else empty

    left_distance = float(np.linalg.norm(kps[2] - kps[0]))
    right_distance = float(np.linalg.norm(kps[2] - kps[1]))
    eye_symmetry = min(left_distance, right_distance) / max(left_distance, right_distance, 1.0)
    pose_risk = max(
        float(np.clip((abs(float(yaw)) - 54.0) / 20.0, 0.0, 1.0)),
        float(np.clip((0.48 - eye_symmetry) / 0.25, 0.0, 1.0)),
        float(np.clip((0.72 - float(quality)) / 0.35, 0.0, 1.0)),
    )

    restore_mask = empty.copy()
    for eye in kps[:2]:
        cx, cy = int(round(float(eye[0]))), int(round(float(eye[1])))
        region = np.zeros_like(empty)
        cv2.ellipse(region, (cx, cy), (radius_x, radius_y), 0, 0, 360, 255, -1)
        hand_near = bool(np.any((proximity > 24) & (region > 0)))
        strength = max(pose_risk, 0.92 if hand_near else 0.0)
        if strength > 0.0:
            restore_mask = np.maximum(
                restore_mask,
                (region.astype(np.float32) * strength).astype(np.uint8),
            )

    if not np.any(restore_mask):
        return processed, restore_mask
    blur = max(5, (int(eye_span * 0.20) | 1))
    restore_mask = cv2.GaussianBlur(restore_mask, (blur, blur), 0)
    return composite_original(processed, original, restore_mask), restore_mask


def blend_face_region(swapped: np.ndarray, original: np.ndarray, face: Any, strength: float) -> np.ndarray:
    """Fade only the current face region; never blend an entire old frame."""
    if strength >= 0.999:
        return swapped
    geometry = _face_geometry(face)
    if geometry is None or strength <= 0.001:
        return original
    bbox, _kps, _score = geometry
    mask = np.zeros(original.shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = bbox.astype(int)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    axes = (max(1, int((x2 - x1) * 0.52)), max(1, int((y2 - y1) * 0.56)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, int(255 * strength), -1)
    blur = max(3, (int(max(axes) * 0.12) | 1))
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    return composite_original(swapped, original, 255 - mask)
