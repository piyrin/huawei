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


if __name__ == "__main__":
    unittest.main()
