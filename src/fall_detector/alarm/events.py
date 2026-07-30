from __future__ import annotations

import json
import sys
import urllib.request
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from fall_detector.schemas import AlarmEvent, FallDecision


class EventSink(ABC):
    @abstractmethod
    def emit(self, event: AlarmEvent) -> None:
        """Publish one confirmed fall event."""

    def close(self) -> None:
        """Release sink resources."""


class JsonlEventSink(EventSink):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def emit(self, event: AlarmEvent) -> None:
        self._handle.write(
            json.dumps(event.to_dict(), ensure_ascii=False) + "\n"
        )
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class SoundEventSink(EventSink):
    def emit(self, event: AlarmEvent) -> None:
        del event
        if sys.platform == "win32":
            import winsound

            winsound.Beep(1600, 350)
        else:
            print("\a", end="", flush=True)


class HttpEventSink(EventSink):
    def __init__(self, url: str, timeout: float = 1.0) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError("Webhook URL must start with http:// or https://")
        self.url = url
        self.timeout = float(timeout)

    def emit(self, event: AlarmEvent) -> None:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(event.to_dict()).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response.read(1)


class CompositeEventSink(EventSink):
    def __init__(self, sinks: list[EventSink]) -> None:
        self.sinks = list(sinks)
        self.errors: list[dict[str, str]] = []

    def emit(self, event: AlarmEvent) -> None:
        for sink in self.sinks:
            try:
                sink.emit(event)
            except Exception as exc:
                self.errors.append(
                    {
                        "sink": type(sink).__name__,
                        "event_id": event.event_id,
                        "error": str(exc),
                    }
                )

    def close(self) -> None:
        for sink in self.sinks:
            try:
                sink.close()
            except Exception as exc:
                self.errors.append(
                    {"sink": type(sink).__name__, "error": str(exc)}
                )


@dataclass(slots=True)
class _PendingClip:
    path: Path
    end_timestamp: float
    frames: list[tuple[float, bytes]] = field(default_factory=list)


class EventClipRecorder:
    def __init__(
        self,
        output_dir: str | Path,
        fps: float,
        pre_seconds: float = 5.0,
        post_seconds: float = 10.0,
        jpeg_quality: int = 80,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.pre_seconds = float(pre_seconds)
        self.post_seconds = float(post_seconds)
        self.jpeg_quality = int(jpeg_quality)
        self._buffer: deque[tuple[float, bytes]] = deque()
        self._pending: list[_PendingClip] = []
        self.completed_paths: list[Path] = []

    def push(self, timestamp: float, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            raise RuntimeError("Unable to encode event-buffer frame")
        item = (float(timestamp), encoded.tobytes())
        self._buffer.append(item)
        cutoff = float(timestamp) - self.pre_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()
        for pending in self._pending:
            pending.frames.append(item)
        self.flush_finished(timestamp)

    def trigger(self, event_id: str, timestamp: float) -> Path:
        path = self.output_dir / f"{event_id}.mp4"
        self._pending.append(
            _PendingClip(
                path=path,
                end_timestamp=float(timestamp) + self.post_seconds,
                frames=list(self._buffer),
            )
        )
        return path

    def flush_finished(self, timestamp: float) -> None:
        ready = [
            item for item in self._pending if item.end_timestamp <= timestamp
        ]
        self._pending = [
            item for item in self._pending if item.end_timestamp > timestamp
        ]
        for item in ready:
            self._write_clip(item)

    def _write_clip(self, pending: _PendingClip) -> None:
        if not pending.frames:
            return
        first = cv2.imdecode(
            np.frombuffer(pending.frames[0][1], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if first is None:
            return
        height, width = first.shape[:2]
        writer = cv2.VideoWriter(
            str(pending.path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create event clip: {pending.path}")
        try:
            for _, encoded in pending.frames:
                frame = cv2.imdecode(
                    np.frombuffer(encoded, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if frame is None:
                    continue
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
        finally:
            writer.release()
        self.completed_paths.append(pending.path)

    def close(self) -> None:
        pending = self._pending
        self._pending = []
        for item in pending:
            self._write_clip(item)


class AlarmManager:
    def __init__(
        self,
        sink: EventSink,
        recorder: EventClipRecorder,
        *,
        modality: str,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.sink = sink
        self.recorder = recorder
        self.modality = modality
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_alarm: dict[int, float] = {}
        self._counter = 0

    def process(
        self,
        frame: np.ndarray,
        decisions: list[FallDecision],
        timestamp: float,
    ) -> list[AlarmEvent]:
        self.recorder.push(timestamp, frame)
        events: list[AlarmEvent] = []
        for decision in decisions:
            if not decision.alarm_triggered:
                continue
            previous = self._last_alarm.get(decision.track_id)
            if (
                previous is not None
                and decision.timestamp - previous < self.cooldown_seconds
            ):
                continue
            self._counter += 1
            event_id = (
                f"fall_{int(round(decision.timestamp * 1000)):012d}_"
                f"t{decision.track_id:03d}_{self._counter:04d}"
            )
            clip_path = self.recorder.trigger(event_id, decision.timestamp)
            event = AlarmEvent(
                event_id=event_id,
                track_id=decision.track_id,
                started_at=decision.timestamp,
                confirmed_at=decision.timestamp,
                confidence=decision.fall_probability,
                modality=self.modality,
                clip_path=str(clip_path.resolve()),
            )
            self._last_alarm[decision.track_id] = decision.timestamp
            self.sink.emit(event)
            events.append(event)
        return events

    def close(self) -> None:
        self.recorder.close()
        self.sink.close()
