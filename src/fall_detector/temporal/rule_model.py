from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fall_detector.schemas import PoseFeature, TemporalPrediction
from fall_detector.temporal.base import TemporalModel


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return float(value >= high)
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


class RuleTemporalModel(TemporalModel):
    def __init__(self, minimum_frames: int = 8) -> None:
        if minimum_frames < 2:
            raise ValueError("minimum_frames must be at least 2")
        self.minimum_frames = int(minimum_frames)

    def predict(
        self,
        sequence: Sequence[PoseFeature],
    ) -> TemporalPrediction:
        if len(sequence) < self.minimum_frames:
            return TemporalPrediction(
                label="warming_up",
                fall_probability=0.0,
                details={"frames": float(len(sequence))},
            )

        vertical_velocities = np.asarray(
            [item.metrics["vertical_velocity"] for item in sequence],
            dtype=np.float32,
        )
        height_changes = np.asarray(
            [item.metrics["height_change_rate"] for item in sequence],
            dtype=np.float32,
        )
        torso_angles = np.asarray(
            [item.metrics["torso_angle"] for item in sequence],
            dtype=np.float32,
        )
        torso_velocities = np.asarray(
            [abs(item.metrics["torso_velocity"]) for item in sequence],
            dtype=np.float32,
        )

        recent_count = min(6, len(sequence))
        recent = sequence[-recent_count:]
        lying_ratio = float(
            np.mean([item.metrics["is_lying"] for item in recent])
        )
        low_position_ratio = float(
            np.mean([item.metrics["low_position"] for item in recent])
        )
        visible_ratio = float(
            np.mean([item.metrics["visible_ratio"] for item in sequence])
        )

        max_drop = float(np.max(vertical_velocities))
        max_height_change = float(np.max(height_changes))
        max_torso_angle = float(np.max(torso_angles))
        max_torso_velocity = float(np.max(torso_velocities))

        components = {
            "drop": _ramp(max_drop, 0.08, 0.45),
            "height_change": _ramp(max_height_change, 0.05, 0.45),
            "torso_angle": _ramp(max_torso_angle, 35.0, 80.0),
            "torso_rotation": _ramp(max_torso_velocity, 20.0, 140.0),
            "lying": lying_ratio,
            "low_position": low_position_ratio,
        }
        probability = (
            0.34 * components["drop"]
            + 0.08 * components["height_change"]
            + 0.20 * components["torso_angle"]
            + 0.13 * components["torso_rotation"]
            + 0.15 * components["lying"]
            + 0.10 * components["low_position"]
        )

        # Avoid overconfidence when almost all keypoints are missing.
        confidence_factor = 0.65 + 0.35 * visible_ratio
        probability = float(np.clip(probability * confidence_factor, 0.0, 1.0))

        if probability >= 0.68:
            label = "fall"
        elif probability >= 0.50:
            label = "suspect"
        elif lying_ratio >= 0.60:
            label = "lying"
        else:
            label = "normal"

        return TemporalPrediction(
            label=label,
            fall_probability=probability,
            details={
                **components,
                "visible_ratio": visible_ratio,
                "frames": float(len(sequence)),
            },
        )
