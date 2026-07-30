from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.features import PoseFeatureExtractor
from fall_detector.schemas import TrackedPose


def upright_keypoints() -> np.ndarray:
    points = np.zeros((17, 3), dtype=np.float32)
    points[:, 2] = 1.0
    points[5, :2] = (40, 60)
    points[6, :2] = (60, 60)
    points[11, :2] = (42, 120)
    points[12, :2] = (58, 120)
    points[13, :2] = (44, 150)
    points[14, :2] = (56, 150)
    points[15, :2] = (45, 185)
    points[16, :2] = (55, 185)
    return points


def lying_keypoints() -> np.ndarray:
    points = np.zeros((17, 3), dtype=np.float32)
    points[:, 2] = 1.0
    points[5, :2] = (60, 100)
    points[6, :2] = (60, 120)
    points[11, :2] = (120, 100)
    points[12, :2] = (120, 120)
    points[13, :2] = (145, 100)
    points[14, :2] = (145, 120)
    points[15, :2] = (175, 100)
    points[16, :2] = (175, 120)
    return points


class PoseFeatureExtractorTests(unittest.TestCase):
    def test_feature_vector_has_stable_shape(self) -> None:
        extractor = PoseFeatureExtractor()
        pose = TrackedPose(
            track_id=1,
            bbox=np.asarray([20, 10, 80, 190], dtype=np.float32),
            keypoints=upright_keypoints(),
            score=0.9,
            timestamp=0.0,
        )
        feature = extractor.extract(pose, (200, 200, 3))
        self.assertEqual(feature.vector.shape, (60,))
        self.assertFalse(feature.is_lying)
        self.assertGreater(feature.metrics["visible_ratio"], 0.9)

    def test_horizontal_pose_is_lying(self) -> None:
        extractor = PoseFeatureExtractor()
        pose = TrackedPose(
            track_id=7,
            bbox=np.asarray([10, 80, 190, 140], dtype=np.float32),
            keypoints=lying_keypoints(),
            score=0.9,
            timestamp=1.0,
        )
        feature = extractor.extract(pose, (200, 200, 3))
        self.assertTrue(feature.is_lying)
        self.assertGreater(feature.metrics["torso_angle"], 60.0)

    def test_optional_motion_branch_extends_feature_vector(self) -> None:
        extractor = PoseFeatureExtractor(motion_enabled=True, motion_roi_size=16)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[10:190, 20:80] = 200
        pose = TrackedPose(
            track_id=3,
            bbox=np.asarray([20, 10, 80, 190], dtype=np.float32),
            keypoints=upright_keypoints(),
            score=0.9,
            timestamp=0.0,
        )
        first = extractor.extract(pose, frame)
        pose.timestamp = 0.1
        shifted = np.roll(frame, 5, axis=0)
        second = extractor.extract(pose, shifted)
        self.assertEqual(first.vector.shape, (68,))
        self.assertEqual(extractor.feature_size, 68)
        self.assertGreaterEqual(second.metrics["motion_energy"], 0.0)

    def test_motion_branch_is_robust_to_absolute_brightness_shift(self) -> None:
        rng = np.random.default_rng(7)
        first_frame = np.zeros((200, 200, 3), dtype=np.uint8)
        texture = rng.integers(
            30,
            170,
            size=(180, 60, 1),
            dtype=np.uint8,
        )
        first_frame[10:190, 20:80] = texture
        second_frame = np.roll(first_frame, 4, axis=0)
        bright_first = np.clip(
            first_frame.astype(np.int16) + 40,
            0,
            255,
        ).astype(np.uint8)
        bright_second = np.clip(
            second_frame.astype(np.int16) + 40,
            0,
            255,
        ).astype(np.uint8)

        def motion_vector(frames: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
            extractor = PoseFeatureExtractor(
                motion_enabled=True,
                motion_roi_size=16,
            )
            pose = TrackedPose(
                track_id=4,
                bbox=np.asarray([20, 10, 80, 190], dtype=np.float32),
                keypoints=upright_keypoints(),
                score=0.9,
                timestamp=0.0,
            )
            extractor.extract(pose, frames[0])
            pose.timestamp = 0.1
            return extractor.extract(pose, frames[1]).vector[-8:]

        np.testing.assert_allclose(
            motion_vector((first_frame, second_frame)),
            motion_vector((bright_first, bright_second)),
            atol=0.03,
        )


if __name__ == "__main__":
    unittest.main()
