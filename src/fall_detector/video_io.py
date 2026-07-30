from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from fall_detector.schemas import FallDecision


class VideoReader:
    def __init__(self, source: str | int, sample_fps: float | None = None) -> None:
        self.source = source
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {source}")

        detected_fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.source_fps = detected_fps if detected_fps > 0.0 else 25.0
        if sample_fps is None or sample_fps <= 0.0:
            self.output_fps = self.source_fps
        else:
            self.output_fps = min(float(sample_fps), self.source_fps)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_index = 0
        emitted_index = 0
        next_sample_time = 0.0
        sample_period = 1.0 / self.output_fps

        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            timestamp = frame_index / self.source_fps
            frame_index += 1
            if timestamp + 1e-9 < next_sample_time:
                continue
            yield emitted_index, timestamp, frame
            emitted_index += 1
            next_sample_time += sample_period

    def close(self) -> None:
        self.capture.release()


class VideoWriter:
    def __init__(self, path: str | Path, fps: float) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._writer: cv2.VideoWriter | None = None

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            height, width = frame.shape[:2]
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.path),
                codec,
                self.fps,
                (width, height),
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Unable to create output video: {self.path}")
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()


class EventLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def log(self, decision: FallDecision) -> None:
        if not decision.state_changed:
            return
        payload = {
            "timestamp": round(decision.timestamp, 3),
            "track_id": decision.track_id,
            "label": decision.label,
            "fall_probability": round(decision.fall_probability, 4),
            "previous_state": decision.previous_state.value,
            "state": decision.state.value,
            "alarm_triggered": decision.alarm_triggered,
        }
        self._handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()
