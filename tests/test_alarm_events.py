from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401

from fall_detector.alarm.events import (
    AlarmManager,
    CompositeEventSink,
    EventClipRecorder,
    EventSink,
)
from fall_detector.schemas import AlarmEvent, AlarmState, FallDecision


class CollectSink(EventSink):
    def __init__(self, fail: bool = False) -> None:
        self.events: list[AlarmEvent] = []
        self.fail = fail

    def emit(self, event: AlarmEvent) -> None:
        if self.fail:
            raise RuntimeError("offline")
        self.events.append(event)


def confirmed(track_id: int, timestamp: float) -> FallDecision:
    return FallDecision(
        track_id=track_id,
        label="fall",
        fall_probability=0.9,
        state=AlarmState.CONFIRMED,
        previous_state=AlarmState.FALLING,
        timestamp=timestamp,
    )


class AlarmEventTests(unittest.TestCase):
    def test_event_is_deduplicated_and_clip_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            collector = CollectSink()
            composite = CompositeEventSink([CollectSink(fail=True), collector])
            recorder = EventClipRecorder(
                temporary,
                fps=4.0,
                pre_seconds=0.5,
                post_seconds=0.5,
            )
            manager = AlarmManager(
                composite,
                recorder,
                modality="thermal",
                cooldown_seconds=10.0,
            )
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            manager.process(frame, [], 0.0)
            first = manager.process(frame, [confirmed(1, 0.5)], 0.5)
            duplicate = manager.process(frame, [confirmed(1, 0.6)], 0.6)
            manager.process(frame, [], 1.1)
            manager.close()

            self.assertEqual(len(first), 1)
            self.assertEqual(duplicate, [])
            self.assertEqual(len(collector.events), 1)
            self.assertEqual(collector.events[0].modality, "thermal")
            self.assertTrue(Path(collector.events[0].clip_path).is_file())
            self.assertEqual(len(composite.errors), 1)


if __name__ == "__main__":
    unittest.main()
