from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fall_detector.schemas import PoseDetection, TrackedPose


def bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))

    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, float(first[2] - first[0])) * max(
        0.0, float(first[3] - first[1])
    )
    second_area = max(0.0, float(second[2] - second[0])) * max(
        0.0, float(second[3] - second[1])
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


@dataclass(slots=True)
class _Track:
    track_id: int
    bbox: np.ndarray
    keypoints: np.ndarray
    score: float
    missed_frames: int = 0


class IoUTracker:
    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_missing_frames: int = 8,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_missing_frames < 0:
            raise ValueError("max_missing_frames must be non-negative")
        self.iou_threshold = float(iou_threshold)
        self.max_missing_frames = int(max_missing_frames)
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1

    @property
    def active_track_ids(self) -> set[int]:
        return set(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def update(
        self,
        detections: list[PoseDetection],
        timestamp: float,
    ) -> list[TrackedPose]:
        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for detection_index, detection in enumerate(detections):
                overlap = bbox_iou(track.bbox, detection.bbox)
                if overlap >= self.iou_threshold:
                    candidates.append((overlap, track_id, detection_index))
        candidates.sort(reverse=True)

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        assignments: dict[int, int] = {}

        for _, track_id, detection_index in candidates:
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)
            assignments[detection_index] = track_id

        for track_id, track in list(self._tracks.items()):
            if track_id not in matched_tracks:
                track.missed_frames += 1
                if track.missed_frames > self.max_missing_frames:
                    del self._tracks[track_id]

        current: list[TrackedPose] = []
        for detection_index, detection in enumerate(detections):
            track_id = assignments.get(detection_index)
            if track_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._tracks[track_id] = _Track(
                    track_id=track_id,
                    bbox=detection.bbox.copy(),
                    keypoints=detection.keypoints.copy(),
                    score=detection.score,
                )
            else:
                track = self._tracks[track_id]
                track.bbox = detection.bbox.copy()
                track.keypoints = detection.keypoints.copy()
                track.score = detection.score
                track.missed_frames = 0

            current.append(
                TrackedPose(
                    track_id=track_id,
                    bbox=detection.bbox.copy(),
                    keypoints=detection.keypoints.copy(),
                    score=detection.score,
                    timestamp=float(timestamp),
                )
            )

        return sorted(current, key=lambda item: item.track_id)
