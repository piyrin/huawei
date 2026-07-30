from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.alarm import FallStateMachine
from fall_detector.features import PoseFeatureExtractor
from fall_detector.pipeline import FallDetectionPipeline
from fall_detector.pose.base import PoseBackend
from fall_detector.schemas import PoseDetection
from fall_detector.temporal import RuleTemporalModel
from fall_detector.tracking import IoUTracker


class FakePoseBackend(PoseBackend):
    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        keypoints = np.zeros((17, 3), dtype=np.float32)
        keypoints[:, 2] = 1.0
        keypoints[5, :2] = (35, 35)
        keypoints[6, :2] = (55, 35)
        keypoints[11, :2] = (37, 65)
        keypoints[12, :2] = (53, 65)
        return [
            PoseDetection(
                bbox=np.asarray([20, 10, 70, 95], dtype=np.float32),
                keypoints=keypoints,
                score=0.9,
            )
        ]


class PipelineTests(unittest.TestCase):
    def test_process_frame_returns_tracked_result(self) -> None:
        pipeline = FallDetectionPipeline(
            pose_backend=FakePoseBackend(),
            tracker=IoUTracker(),
            feature_extractor=PoseFeatureExtractor(),
            temporal_model=RuleTemporalModel(minimum_frames=2),
            state_machine=FallStateMachine(),
            window_size=4,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        first = pipeline.process_frame(frame, timestamp=0.0)
        second = pipeline.process_frame(frame, timestamp=0.1)
        self.assertEqual(len(first.tracked_poses), 1)
        self.assertEqual(first.tracked_poses[0].track_id, 1)
        self.assertEqual(second.tracked_poses[0].track_id, 1)
        self.assertEqual(len(second.decisions), 1)


if __name__ == "__main__":
    unittest.main()
