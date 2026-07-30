from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.schemas import PoseDetection
from fall_detector.tracking import IoUTracker, bbox_iou


def detection(box: list[float]) -> PoseDetection:
    return PoseDetection(
        bbox=np.asarray(box, dtype=np.float32),
        keypoints=np.zeros((17, 3), dtype=np.float32),
        score=0.9,
    )


class IoUTrackerTests(unittest.TestCase):
    def test_bbox_iou(self) -> None:
        first = np.asarray([0, 0, 10, 10], dtype=np.float32)
        second = np.asarray([5, 5, 15, 15], dtype=np.float32)
        self.assertAlmostEqual(bbox_iou(first, second), 25 / 175)

    def test_track_id_is_preserved(self) -> None:
        tracker = IoUTracker(iou_threshold=0.2)
        first = tracker.update([detection([10, 10, 50, 90])], 0.0)
        second = tracker.update([detection([12, 12, 52, 92])], 0.1)
        self.assertEqual(first[0].track_id, second[0].track_id)

    def test_new_person_receives_new_id(self) -> None:
        tracker = IoUTracker(iou_threshold=0.2)
        first = tracker.update([detection([10, 10, 50, 90])], 0.0)
        second = tracker.update([detection([100, 10, 140, 90])], 0.1)
        self.assertNotEqual(first[0].track_id, second[0].track_id)


if __name__ == "__main__":
    unittest.main()
