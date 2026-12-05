import unittest

import cv2
import numpy as np

from modules.live_camera_tracking import (
    LiveFaceTracker,
    LiveHandOcclusionMask,
    blend_face_region,
    composite_original,
)


class _Face:
    def __init__(self, bbox, kps, score=0.95):
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.kps = np.asarray(kps, dtype=np.float32)
        self.det_score = score


def _face(nose_x=50.0, offset_x=0.0, score=0.95):
    kps = [[35, 42], [65, 42], [nose_x, 56], [40, 70], [60, 70]]
    return _Face([20 + offset_x, 20, 80 + offset_x, 90],
                 np.asarray(kps, dtype=np.float32) + [offset_x, 0], score)


class LiveFaceTrackerTests(unittest.TestCase):
    def test_tracker_updates_the_current_detection_without_copying_it(self):
        tracker = LiveFaceTracker()
        detection = _face()
        result = tracker.update(detection)
        self.assertIs(result.face, detection)

    def test_slow_motion_is_smoothed(self):
        tracker = LiveFaceTracker()
        first = tracker.update(_face())
        second = tracker.update(_face(offset_x=4))
        self.assertIsNotNone(first)
        self.assertGreater(second.face.kps[0, 0], first.face.kps[0, 0])
        self.assertLess(second.face.kps[0, 0], 39.0)

    def test_fast_motion_favors_current_detection(self):
        tracker = LiveFaceTracker()
        tracker.update(_face())
        result = tracker.update(_face(offset_x=25))
        self.assertGreater(result.face.kps[0, 0], 55.0)

    def test_profile_fades_and_missing_face_is_not_reused(self):
        tracker = LiveFaceTracker()
        front = tracker.update(_face())
        profile = tracker.update(_face(nose_x=70))
        self.assertGreater(front.strength, profile.strength)
        self.assertIsNone(tracker.update(None))


class LiveOcclusionTests(unittest.TestCase):
    def test_entering_finger_is_preserved_inside_face(self):
        masker = LiveHandOcclusionMask()
        base = np.full((120, 100, 3), 90, dtype=np.uint8)
        cv2.circle(base, (50, 55), 28, (130, 130, 130), -1)
        face = _face()
        self.assertFalse(masker.compute(base, face).any())
        covered = base.copy()
        cv2.rectangle(covered, (46, 15), (56, 68), (210, 180, 150), -1)
        mask = masker.compute(covered, face)
        self.assertGreater(int(mask[45, 50]), 128)
        self.assertEqual(int(mask[110, 90]), 0)

    def test_entering_finger_is_detected_at_hairline(self):
        masker = LiveHandOcclusionMask()
        base = np.full((140, 120, 3), 80, dtype=np.uint8)
        cv2.ellipse(base, (50, 55), (32, 44), 0, 0, 360, (125, 125, 125), -1)
        face = _face()
        masker.compute(base, face)
        covered = base.copy()
        cv2.rectangle(covered, (47, 0), (57, 34), (220, 180, 150), -1)
        mask = masker.compute(covered, face)
        self.assertGreater(int(mask[24, 52]), 128)

    def test_reset_drops_held_occlusion(self):
        masker = LiveHandOcclusionMask()
        base = np.zeros((120, 100, 3), dtype=np.uint8)
        masker.compute(base, _face())
        changed = base.copy(); changed[10:70, 48:55] = 255
        self.assertTrue(masker.compute(changed, _face()).any())
        masker.reset()
        self.assertFalse(masker.compute(changed, _face()).any())

    def test_paused_low_contrast_finger_stays_over_eye_then_clears(self):
        masker = LiveHandOcclusionMask()
        base = np.full((120, 100, 3), 90, dtype=np.uint8)
        cv2.circle(base, (50, 55), 28, (130, 130, 130), -1)
        face = _face()
        masker.compute(base, face)
        covered = base.copy()
        # Only 20 intensity levels from the face: representative of weak/red
        # lighting where the previous threshold intermittently missed it.
        cv2.rectangle(covered, (47, 25), (55, 54), (150, 150, 150), -1)
        mask = masker.compute(covered, face)
        self.assertGreater(int(mask[40, 51]), 128)
        for _ in range(5):
            mask = masker.compute(covered, face)
        self.assertGreater(int(mask[40, 51]), 128)
        for _ in range(4):
            mask = masker.compute(base, face)
        self.assertLess(int(mask[40, 51]), 32)

    def test_final_composite_restores_original_pixels(self):
        original = np.full((20, 20, 3), 30, dtype=np.uint8)
        processed = np.full((20, 20, 3), 220, dtype=np.uint8)
        mask = np.zeros((20, 20), dtype=np.uint8); mask[5:15, 5:15] = 255
        result = composite_original(processed, original, mask)
        self.assertTrue(np.all(result[10, 10] == 30))
        self.assertTrue(np.all(result[0, 0] == 220))

    def test_pose_blend_does_not_change_pixels_outside_face(self):
        original = np.full((100, 100, 3), 20, dtype=np.uint8)
        swapped = np.full((100, 100, 3), 200, dtype=np.uint8)
        result = blend_face_region(swapped, original, _face(), 0.5)
        self.assertTrue(np.all(result[0, 0] == 20))
        self.assertGreater(int(result[55, 50, 0]), 20)


if __name__ == "__main__":
    unittest.main()
