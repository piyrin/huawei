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

    def test_multitask_lying_probability_can_supply_landing_evidence(self) -> None:
        machine = FallStateMachine(
            suspect_threshold=0.5,
            confirm_threshold=0.7,
            reset_threshold=0.3,
            confirm_frames=2,
            lying_seconds=0.4,
            lying_probability_threshold=0.6,
            confirmation_timeout=1.5,
        )
        event = TemporalPrediction(
            label="fall",
            fall_probability=0.9,
            details={"lying_probability": 0.1},
        )
        machine.update(9, event, False, timestamp=0.0)
        decision = machine.update(9, event, False, timestamp=0.1)
        self.assertEqual(decision.state, AlarmState.FALLING)
        landing = TemporalPrediction(
            label="lie",
            fall_probability=0.1,
            details={"lying_probability": 0.9},
        )
        machine.update(9, landing, False, timestamp=0.3)
        decision = machine.update(9, landing, False, timestamp=0.6)
        self.assertEqual(decision.state, AlarmState.CONFIRMED)

    def test_falling_candidate_expires_without_landing_evidence(self) -> None:
        machine = FallStateMachine(
            suspect_threshold=0.5,
            confirm_threshold=0.7,
            reset_threshold=0.3,
            confirm_frames=1,
            lying_seconds=0.4,
            confirmation_timeout=0.8,
        )
        decision = machine.update(
            10,
            self.prediction(0.9),
            False,
            timestamp=0.0,
        )
        self.assertEqual(decision.state, AlarmState.FALLING)
        decision = machine.update(
            10,
            self.prediction(0.9),
            False,
            timestamp=0.9,
        )
        self.assertEqual(decision.state, AlarmState.NORMAL)

    def test_voluntary_lie_probability_vetoes_moderate_event(self) -> None:
        machine = FallStateMachine(
            suspect_threshold=0.4,
            confirm_threshold=0.6,
            confirm_frames=1,
            lying_seconds=0.0,
            adl_veto_threshold=0.7,
            high_confidence_threshold=0.95,
        )
        prediction = TemporalPrediction(
            label="lie",
            fall_probability=0.8,
            details={
                "event_probability": 0.8,
                "landing_probability": 0.9,
                "lie": 0.9,
            },
        )
        decision = machine.update(20, prediction, True, timestamp=0.0)
        self.assertEqual(decision.state, AlarmState.NORMAL)

    def test_low_reliability_path_confirms_persistent_nir_event(self) -> None:
        machine = FallStateMachine(
            suspect_threshold=0.4,
            confirm_threshold=0.7,
            confirm_frames=1,
            lying_seconds=0.4,
            low_reliability_threshold=0.5,
            low_reliability_confirm_frames=2,
        )
        prediction = TemporalPrediction(
            label="fall",
            fall_probability=0.85,
            details={
                "event_probability": 0.85,
                "landing_probability": 0.1,
                "pose_reliability": 0.2,
            },
        )
        first = machine.update(21, prediction, False, timestamp=0.0)
        self.assertEqual(first.state, AlarmState.FALLING)
        second = machine.update(21, prediction, False, timestamp=0.2)
        self.assertEqual(second.state, AlarmState.CONFIRMED)


if __name__ == "__main__":
    unittest.main()
