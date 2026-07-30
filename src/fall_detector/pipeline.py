from __future__ import annotations

from collections import defaultdict, deque
from time import perf_counter

import numpy as np

from fall_detector.alarm.state_machine import FallStateMachine
from fall_detector.features.pose_features import PoseFeatureExtractor
from fall_detector.infrared import InfraredPreprocessor
from fall_detector.pose.base import PoseBackend
from fall_detector.schemas import FrameResult, PoseFeature
from fall_detector.temporal.base import TemporalModel
from fall_detector.tracking.iou_tracker import IoUTracker


class FallDetectionPipeline:
    def __init__(
        self,
        pose_backend: PoseBackend,
        tracker: IoUTracker,
        feature_extractor: PoseFeatureExtractor,
        temporal_model: TemporalModel,
        state_machine: FallStateMachine,
        window_size: int = 32,
        frame_preprocessor: InfraredPreprocessor | None = None,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        self.pose_backend = pose_backend
        self.tracker = tracker
        self.feature_extractor = feature_extractor
        self.temporal_model = temporal_model
        self.state_machine = state_machine
        self.window_size = int(window_size)
        self.frame_preprocessor = frame_preprocessor
        self._buffers: dict[int, deque[PoseFeature]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )

    def reset(self) -> None:
        self._buffers.clear()
        self.tracker.reset()
        self.feature_extractor.reset()
        self.state_machine.reset()

    def close(self) -> None:
        self.pose_backend.close()

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
    ) -> FrameResult:
        total_started = perf_counter()
        processed_frame = (
            self.frame_preprocessor.process(frame)
            if self.frame_preprocessor is not None
            else frame
        )
        preprocessing_ms = (
            self.frame_preprocessor.last_ms
            if self.frame_preprocessor is not None
            else 0.0
        )

        # Infrared / thermal preprocessing (training-free adaptation).
        inference_frame = frame
        ir_modality = "rgb"
        if self.preprocessor is not None:
            inference_frame = self.preprocessor.process(frame)
            ir_modality = self.preprocessor.last_modality

        inference_started = perf_counter()
        detections = self.pose_backend.infer(processed_frame)
        inference_ms = (perf_counter() - inference_started) * 1000.0

        tracked_poses = self.tracker.update(detections, timestamp=timestamp)
        active_track_ids = self.tracker.active_track_ids

        for track_id in set(self._buffers) - active_track_ids:
            del self._buffers[track_id]
        self.feature_extractor.forget_missing(active_track_ids)
        self.state_machine.forget_missing(active_track_ids)

        decisions = []
        for pose in tracked_poses:
            feature = self.feature_extractor.extract(pose, processed_frame)
            sequence = self._buffers[pose.track_id]
            sequence.append(feature)

            prediction = self.temporal_model.predict(tuple(sequence))
            decision = self.state_machine.update(
                track_id=pose.track_id,
                prediction=prediction,
                is_lying=feature.is_lying,
                timestamp=timestamp,
            )
            decisions.append(decision)

        total_ms = (perf_counter() - total_started) * 1000.0
        return FrameResult(
            tracked_poses=tracked_poses,
            decisions=decisions,
            inference_ms=inference_ms,
            total_ms=total_ms,
            metadata={
                "detections": len(detections),
                "active_tracks": len(active_track_ids),
                "preprocessing_ms": preprocessing_ms,
                "modality": (
                    self.frame_preprocessor.modality
                    if self.frame_preprocessor is not None
                    else "rgb"
                ),
                "pose_timings_ms": dict(
                    getattr(self.pose_backend, "last_timings_ms", {})
                ),
            },
        )
