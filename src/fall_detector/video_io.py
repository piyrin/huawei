from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from fall_detector.schemas import FallDecision


class VideoReader:
    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        source: str | int,
        sample_fps: float | None = None,
        directory_fps: float = 25.0,
    ) -> None:
        self.source = source
        source_path = Path(source) if isinstance(source, str) else None
        self._image_paths: list[Path] | None = None
        self.capture: cv2.VideoCapture | None = None
        if source_path is not None and source_path.is_dir():
            self._image_paths = sorted(
                path
                for path in source_path.iterdir()
                if path.is_file() and path.suffix.lower() in self.IMAGE_SUFFIXES
            )
            if not self._image_paths:
                raise RuntimeError(f"No image frames found in: {source}")
            first = cv2.imread(str(self._image_paths[0]), cv2.IMREAD_UNCHANGED)
            if first is None:
                raise RuntimeError(f"Unable to read image frame: {self._image_paths[0]}")
            self.source_fps = float(directory_fps)
            self.width = int(first.shape[1])
            self.height = int(first.shape[0])
            detected_fps = self.source_fps
        else:
            self.capture = cv2.VideoCapture(source)
            if not self.capture.isOpened():
                raise RuntimeError(f"Unable to open video source: {source}")

            detected_fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            self.source_fps = detected_fps if detected_fps > 0.0 else 25.0
            self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if sample_fps is None or sample_fps <= 0.0:
            self.output_fps = self.source_fps
        else:
            self.output_fps = min(float(sample_fps), self.source_fps)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_index = 0
        emitted_index = 0
        next_sample_time = 0.0
        sample_period = 1.0 / self.output_fps

        while True:
            if self._image_paths is not None:
                if frame_index >= len(self._image_paths):
                    break
                frame = cv2.imread(
                    str(self._image_paths[frame_index]),
                    cv2.IMREAD_UNCHANGED,
                )
                ok = frame is not None
            else:
                assert self.capture is not None
                ok, frame = self.capture.read()
            if not ok or frame is None:
                if self._image_paths is not None:
                    frame_index += 1
                    continue
                break
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            timestamp = frame_index / self.source_fps
            frame_index += 1
            if timestamp + 1e-9 < next_sample_time:
                continue
            yield emitted_index, timestamp, frame
            emitted_index += 1
            next_sample_time += sample_period

    def close(self) -> None:
        if self.capture is not None:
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
