from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from fall_detector.schemas import PoseFeature, TrackedPose


@dataclass(slots=True)
class _PreviousPose:
    center_y: float
    bbox_height: float
    torso_angle: float
    timestamp: float
    gray_roi: np.ndarray | None = None
    foreground_center_y: float = 0.5


class PoseFeatureExtractor:
    KEYPOINT_COUNT = 17

    def __init__(
        self,
        keypoint_confidence: float = 0.25,
        lying_aspect_ratio: float = 1.15,
        lying_torso_angle: float = 60.0,
        motion_enabled: bool = False,
        motion_roi_size: int = 32,
    ) -> None:
        self.keypoint_confidence = float(keypoint_confidence)
        self.lying_aspect_ratio = float(lying_aspect_ratio)
        self.lying_torso_angle = float(lying_torso_angle)
        self.motion_enabled = bool(motion_enabled)
        self.motion_roi_size = int(motion_roi_size)
        if self.motion_roi_size < 8:
            raise ValueError("motion_roi_size must be at least 8")
        self._previous: dict[int, _PreviousPose] = {}

    @property
    def feature_size(self) -> int:
        return 68 if self.motion_enabled else 60

    def _motion_features(
        self,
        pose: TrackedPose,
        frame: np.ndarray,
        previous: _PreviousPose | None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (float(value) for value in pose.bbox)
        left = max(0, min(width - 1, int(np.floor(x1))))
        top = max(0, min(height - 1, int(np.floor(y1))))
        right = max(left + 1, min(width, int(np.ceil(x2))))
        bottom = max(top + 1, min(height, int(np.ceil(y2))))
        roi = frame[top:bottom, left:right]
        if roi.ndim == 3:
            gray = np.asarray(
                np.mean(roi[:, :, :3], axis=2),
                dtype=np.uint8,
            )
        else:
            gray = np.asarray(roi, dtype=np.uint8)
        resized = np.asarray(
            cv2.resize(
                gray,
                (self.motion_roi_size, self.motion_roi_size),
                interpolation=cv2.INTER_AREA,
            ),
            dtype=np.uint8,
        )
        raw = resized.astype(np.float32)
        low, high = np.percentile(raw, [5.0, 95.0])
        normalized = np.clip(
            (raw - float(low)) / max(1.0, float(high - low)),
            0.0,
            1.0,
        )
        threshold = float(normalized.mean() + 0.35 * normalized.std())
        mask = normalized >= threshold
        area_ratio = float(mask.mean())
        if np.any(mask):
            ys, xs = np.nonzero(mask)
            foreground_center_y = float(ys.mean() / max(1, self.motion_roi_size - 1))
            foreground_width = float(xs.max() - xs.min() + 1)
            foreground_height = float(ys.max() - ys.min() + 1)
            foreground_aspect = foreground_width / max(1.0, foreground_height)
        else:
            foreground_center_y = 0.5
            foreground_aspect = 1.0

        motion_energy = 0.0
        motion_p90 = 0.0
        foreground_vertical_velocity = 0.0
        if previous is not None and previous.gray_roi is not None:
            previous_raw = previous.gray_roi.astype(np.float32)
            previous_low, previous_high = np.percentile(
                previous_raw,
                [5.0, 95.0],
            )
            previous_normalized = np.clip(
                (previous_raw - float(previous_low))
                / max(1.0, float(previous_high - previous_low)),
                0.0,
                1.0,
            )
            difference = np.abs(normalized - previous_normalized)
            motion_energy = float(np.mean(difference))
            motion_p90 = float(np.percentile(difference, 90.0))
            delta_time = max(1e-3, pose.timestamp - previous.timestamp)
            foreground_vertical_velocity = (
                foreground_center_y - previous.foreground_center_y
            ) / delta_time
        gradient_x = np.abs(np.diff(normalized, axis=1))
        gradient_y = np.abs(np.diff(normalized, axis=0))
        edge_energy = 0.5 * (
            float(gradient_x.mean()) + float(gradient_y.mean())
        )

        vector = np.asarray(
            [
                motion_energy,
                motion_p90,
                area_ratio,
                foreground_aspect,
                foreground_center_y,
                foreground_vertical_velocity,
                edge_energy,
                float(pose.score),
            ],
            dtype=np.float32,
        )
        return vector, resized, foreground_center_y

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
        frame_or_shape: np.ndarray | tuple[int, ...],
    ) -> PoseFeature:
        frame = (
            frame_or_shape
            if isinstance(frame_or_shape, np.ndarray)
            else None
        )
        frame_shape = frame.shape if frame is not None else frame_or_shape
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
        motion_roi = None
        foreground_center_y = 0.5
        if self.motion_enabled:
            if frame is None:
                raise ValueError(
                    "A frame array is required when motion features are enabled"
                )
            motion, motion_roi, foreground_center_y = self._motion_features(
                pose,
                frame,
                previous,
            )
            vector = np.concatenate([vector, motion])
            metrics.update(
                {
                    "motion_energy": float(motion[0]),
                    "motion_p90": float(motion[1]),
                    "foreground_area_ratio": float(motion[2]),
                    "foreground_aspect_ratio": float(motion[3]),
                    "foreground_center_y": float(motion[4]),
                    "foreground_vertical_velocity": float(motion[5]),
                    "edge_energy": float(motion[6]),
                }
            )

        self._previous[pose.track_id] = _PreviousPose(
            center_y=center_y,
            bbox_height=bbox_height,
            torso_angle=torso_angle,
            timestamp=pose.timestamp,
            gray_roi=motion_roi,
            foreground_center_y=foreground_center_y,
        )
        return PoseFeature(
            track_id=pose.track_id,
            vector=vector,
            timestamp=pose.timestamp,
            metrics=metrics,
        )
