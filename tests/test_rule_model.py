from __future__ import annotations

import unittest

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.schemas import PoseFeature
from fall_detector.temporal import RuleTemporalModel


def feature(
    timestamp: float,
    vertical_velocity: float,
    torso_angle: float,
    is_lying: float,
) -> PoseFeature:
    return PoseFeature(
        track_id=1,
        vector=np.zeros((60,), dtype=np.float32),
        timestamp=timestamp,
        metrics={
            "vertical_velocity": vertical_velocity,
            "height_change_rate": max(0.0, vertical_velocity * 0.8),
            "torso_angle": torso_angle,
            "torso_velocity": torso_angle if vertical_velocity > 0.0 else 0.0,
            "is_lying": is_lying,
            "low_position": is_lying,
            "visible_ratio": 1.0,
        },
    )


class RuleTemporalModelTests(unittest.TestCase):
    def test_fall_sequence_scores_above_threshold(self) -> None:
        sequence = [
            feature(index * 0.1, 0.0, 5.0, 0.0)
            for index in range(4)
        ]
        sequence.extend(
            [
                feature(0.4, 0.50, 55.0, 0.0),
                feature(0.5, 0.45, 80.0, 1.0),
                feature(0.6, 0.10, 85.0, 1.0),
                feature(0.7, 0.00, 85.0, 1.0),
            ]
        )
        prediction = RuleTemporalModel(minimum_frames=8).predict(sequence)
        self.assertGreaterEqual(prediction.fall_probability, 0.68)
        self.assertEqual(prediction.label, "fall")

    def test_static_lying_is_not_a_confirmed_fall(self) -> None:
        sequence = [
            feature(index * 0.1, 0.0, 80.0, 1.0)
            for index in range(8)
        ]
        prediction = RuleTemporalModel(minimum_frames=8).predict(sequence)
        self.assertLess(prediction.fall_probability, 0.50)
        self.assertEqual(prediction.label, "lying")


if __name__ == "__main__":
    unittest.main()
