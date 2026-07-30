from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fall_detector.schemas import PoseFeature, TrackedPose


@dataclass(slots=True)
class _PreviousPose:
    center_y: float
    bbox_height: float
    torso_angle: float
    timestamp: float


class PoseFeatureExtractor:
    KEYPOINT_COUNT = 17

    def __init__(
        self,
        keypoint_confidence: float = 0.25,
        lying_aspect_ratio: float = 1.15,
        lying_torso_angle: float = 60.0,
    ) -> None:
        self.keypoint_confidence = float(keypoint_confidence)
        self.lying_aspect_ratio = float(lying_aspect_ratio)
        self.lying_torso_angle = float(lying_torso_angle)
        self._previous: dict[int, _PreviousPose] = {}

    def reset(self) -> None:
        self._previous.clear()

    def forget_missing(self, active_track_ids: set[int]) -> None:
        for track_id in set(self._previous) - active_track_ids:
            del self._previous[track_id]

    def _point(
        self,
        keypoints: np.ndarray,
        indices: tuple[int, ...],
    ) -> np.ndarray | None:
        valid: list[np.ndarray] = []
        for index in indices:
            if index >= len(keypoints):
                continue
            point = keypoints[index]
            confidence = float(point[2]) if len(point) > 2 else 1.0
            if confidence >= self.keypoint_confidence:
                valid.append(np.asarray(point[:2], dtype=np.float32))
        if not valid:
            return None
        return np.mean(np.stack(valid), axis=0)

    def _torso_angle(self, keypoints: np.ndarray, aspect_ratio: float) -> float:
        shoulder = self._point(keypoints, (5, 6))
        hip = self._point(keypoints, (11, 12))
        if shoulder is None or hip is None:
            return 90.0 if aspect_ratio >= self.lying_aspect_ratio else 0.0

        vector = shoulder - hip
        if float(np.linalg.norm(vector)) < 1e-6:
            return 90.0
        return float(
            np.degrees(np.arctan2(abs(float(vector[0])), abs(float(vector[1]))))
        )

    def extract(
        self,
        pose: TrackedPose,
        frame_shape: tuple[int, ...],
    ) -> PoseFeature:
        frame_height, frame_width = frame_shape[:2]
        x1, y1, x2, y2 = (float(value) for value in pose.bbox)
        bbox_width = max(1.0, x2 - x1)
        bbox_height = max(1.0, y2 - y1)
        aspect_ratio = bbox_width / bbox_height
        center_y = ((y1 + y2) * 0.5) / max(1.0, float(frame_height))

        keypoints = np.asarray(pose.keypoints, dtype=np.float32)
        if keypoints.ndim != 2 or keypoints.shape[1] < 2:
            keypoints = np.zeros((self.KEYPOINT_COUNT, 3), dtype=np.float32)
        if keypoints.shape[1] == 2:
            keypoints = np.column_stack(
                [keypoints, np.ones((keypoints.shape[0],), dtype=np.float32)]
            )

        normalized = np.zeros((self.KEYPOINT_COUNT, 3), dtype=np.float32)
        usable = min(self.KEYPOINT_COUNT, len(keypoints))
        if usable:
            normalized[:usable, 0] = (keypoints[:usable, 0] - x1) / bbox_width
            normalized[:usable, 1] = (keypoints[:usable, 1] - y1) / bbox_height
            normalized[:usable, 2] = keypoints[:usable, 2]
            low_confidence = (
                normalized[:usable, 2] < self.keypoint_confidence
            )
            normalized[:usable, 0][low_confidence] = 0.0
            normalized[:usable, 1][low_confidence] = 0.0
            normalized[:usable, :2] = np.clip(
                normalized[:usable, :2], -0.25, 1.25
            )
            normalized[:usable, 2] = np.clip(
                normalized[:usable, 2], 0.0, 1.0
            )

        visible_ratio = float(
            np.mean(normalized[:, 2] >= self.keypoint_confidence)
        )
        torso_angle = self._torso_angle(keypoints, aspect_ratio)

        vertical_velocity = 0.0
        height_change_rate = 0.0
        torso_velocity = 0.0
        previous = self._previous.get(pose.track_id)
        if previous is not None:
            delta_time = max(1e-3, pose.timestamp - previous.timestamp)
            vertical_velocity = (center_y - previous.center_y) / delta_time
            height_change_rate = (
                (previous.bbox_height - bbox_height)
                / max(1.0, previous.bbox_height)
                / delta_time
            )
            torso_velocity = (torso_angle - previous.torso_angle) / delta_time

        is_lying = (
            aspect_ratio >= self.lying_aspect_ratio
            or torso_angle >= self.lying_torso_angle
        )
        low_position = center_y >= 0.55

        metrics = {
            "aspect_ratio": aspect_ratio,
            "center_y": center_y,
            "vertical_velocity": vertical_velocity,
            "height_change_rate": height_change_rate,
            "torso_angle": torso_angle,
            "torso_velocity": torso_velocity,
            "visible_ratio": visible_ratio,
            "is_lying": float(is_lying),
            "low_position": float(low_position),
            "frame_width": float(frame_width),
        }
        extras = np.asarray(
            [
                aspect_ratio,
                center_y,
                vertical_velocity,
                height_change_rate,
                torso_angle / 90.0,
                torso_velocity / 180.0,
                visible_ratio,
                float(is_lying),
                float(low_position),
            ],
            dtype=np.float32,
        )
        vector = np.concatenate([normalized.reshape(-1), extras])

        self._previous[pose.track_id] = _PreviousPose(
            center_y=center_y,
            bbox_height=bbox_height,
            torso_angle=torso_angle,
            timestamp=pose.timestamp,
        )
        return PoseFeature(
            track_id=pose.track_id,
            vector=vector,
            timestamp=pose.timestamp,
            metrics=metrics,
        )
