from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from fall_detector.alarm import FallStateMachine
from fall_detector.schemas import AlarmState, TemporalPrediction


class FallStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.machine = FallStateMachine(
            suspect_threshold=0.5,
            confirm_threshold=0.7,
            reset_threshold=0.3,
            confirm_frames=3,
            reset_frames=3,
            lying_seconds=0.8,
            recovery_frames=3,
            recovery_seconds=1.0,
        )

    @staticmethod
    def prediction(probability: float) -> TemporalPrediction:
        return TemporalPrediction(
            label="fall" if probability >= 0.7 else "normal",
            fall_probability=probability,
        )

    def test_full_alarm_lifecycle(self) -> None:
        decision = self.machine.update(
            1, self.prediction(0.8), False, timestamp=0.0
        )
        self.assertEqual(decision.state, AlarmState.SUSPECT)

        self.machine.update(1, self.prediction(0.8), False, timestamp=0.1)
        decision = self.machine.update(
            1, self.prediction(0.8), False, timestamp=0.2
        )
        self.assertEqual(decision.state, AlarmState.FALLING)

        decision = self.machine.update(
            1, self.prediction(0.8), True, timestamp=1.1
        )
        self.assertEqual(decision.state, AlarmState.CONFIRMED)
        self.assertTrue(decision.alarm_triggered)

        for timestamp in (1.2, 1.3, 1.4):
            decision = self.machine.update(
                1, self.prediction(0.1), False, timestamp=timestamp
            )
        self.assertEqual(decision.state, AlarmState.RECOVERED)

        decision = self.machine.update(
            1, self.prediction(0.1), False, timestamp=2.5
        )
        self.assertEqual(decision.state, AlarmState.NORMAL)

    def test_single_spike_does_not_confirm_alarm(self) -> None:
        self.machine.update(2, self.prediction(0.8), False, timestamp=0.0)
        for timestamp in (0.1, 0.2, 0.3):
            decision = self.machine.update(
                2, self.prediction(0.0), False, timestamp=timestamp
            )
        self.assertEqual(decision.state, AlarmState.NORMAL)

    def test_one_temporal_window_can_confirm_when_calibrated(self) -> None:
        machine = FallStateMachine(
            suspect_threshold=0.10,
            confirm_threshold=0.15,
            reset_threshold=0.05,
            confirm_frames=1,
            lying_seconds=0.0,
        )
        decision = machine.update(
            3, self.prediction(0.8), True, timestamp=2.67
        )
        self.assertEqual(decision.state, AlarmState.CONFIRMED)
        self.assertTrue(decision.alarm_triggered)


if __name__ == "__main__":
    unittest.main()
