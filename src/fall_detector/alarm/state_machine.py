from __future__ import annotations

from dataclasses import dataclass

from fall_detector.schemas import AlarmState, FallDecision, TemporalPrediction


@dataclass(slots=True)
class _AlarmMemory:
    state: AlarmState = AlarmState.NORMAL
    confirm_count: int = 0
    reset_count: int = 0
    recovery_count: int = 0
    rule_count: int = 0
    falling_started_at: float | None = None
    recovered_at: float | None = None


class FallStateMachine:
    def __init__(
        self,
        suspect_threshold: float = 0.50,
        confirm_threshold: float = 0.68,
        reset_threshold: float = 0.30,
        confirm_frames: int = 3,
        reset_frames: int = 5,
        lying_seconds: float = 0.80,
        lying_probability_threshold: float = 0.50,
        landing_probability_threshold: float | None = None,
        confirmation_timeout: float = 1.50,
        adl_veto_threshold: float = 0.75,
        high_confidence_threshold: float = 0.92,
        rule_rescue_threshold: float = 0.78,
        dynamic_rescue_threshold: float = 0.72,
        rule_rescue_frames: int = 2,
        low_reliability_threshold: float = 0.45,
        low_reliability_confirm_frames: int = 2,
        recovery_frames: int = 6,
        recovery_seconds: float = 1.00,
    ) -> None:
        self.suspect_threshold = float(suspect_threshold)
        self.confirm_threshold = float(confirm_threshold)
        self.reset_threshold = float(reset_threshold)
        self.confirm_frames = int(confirm_frames)
        self.reset_frames = int(reset_frames)
        self.lying_seconds = float(lying_seconds)
        self.lying_probability_threshold = float(
            lying_probability_threshold
        )
        self.landing_probability_threshold = float(
            lying_probability_threshold
            if landing_probability_threshold is None
            else landing_probability_threshold
        )
        self.confirmation_timeout = float(confirmation_timeout)
        self.adl_veto_threshold = float(adl_veto_threshold)
        self.high_confidence_threshold = float(high_confidence_threshold)
        self.rule_rescue_threshold = float(rule_rescue_threshold)
        self.dynamic_rescue_threshold = float(dynamic_rescue_threshold)
        self.rule_rescue_frames = int(rule_rescue_frames)
        self.low_reliability_threshold = float(low_reliability_threshold)
        self.low_reliability_confirm_frames = int(
            low_reliability_confirm_frames
        )
        self.recovery_frames = int(recovery_frames)
        self.recovery_seconds = float(recovery_seconds)
        self._memory: dict[int, _AlarmMemory] = {}

    def reset(self) -> None:
        self._memory.clear()

    def forget_missing(self, active_track_ids: set[int]) -> None:
        for track_id in set(self._memory) - active_track_ids:
            del self._memory[track_id]

    def update(
        self,
        track_id: int,
        prediction: TemporalPrediction,
        is_lying: bool,
        timestamp: float,
    ) -> FallDecision:
        memory = self._memory.setdefault(track_id, _AlarmMemory())
        previous_state = memory.state
        details = prediction.details
        probability = float(
            details.get("event_probability", prediction.fall_probability)
        )
        lying_evidence = is_lying or (
            float(details.get("landing_probability", 0.0))
            >= self.landing_probability_threshold
        ) or (
            "landing_probability" not in details
            and float(details.get("lying_probability", 0.0))
            >= self.lying_probability_threshold
        )
        adl_probability = max(
            float(details.get("bend_probability", 0.0)),
            float(details.get("bend", 0.0)),
            float(details.get("sit", 0.0)),
            float(details.get("lie", 0.0)),
        )
        high_confidence = probability >= self.high_confidence_threshold
        vetoed = (
            adl_probability >= self.adl_veto_threshold
            and not high_confidence
        )
        rule_rescue = (
            float(details.get("rule_probability", 0.0))
            >= self.rule_rescue_threshold
            and float(details.get("dynamic_probability", 0.0))
            >= self.dynamic_rescue_threshold
        )
        low_reliability = (
            float(details.get("pose_reliability", 1.0))
            < self.low_reliability_threshold
        )
        event_candidate = (
            probability >= self.suspect_threshold or rule_rescue
        ) and not vetoed

        if rule_rescue and not vetoed:
            memory.rule_count += 1
        else:
            memory.rule_count = 0

        if memory.state is AlarmState.NORMAL:
            if event_candidate:
                memory.state = AlarmState.SUSPECT
                memory.confirm_count = int(
                    probability >= self.confirm_threshold and not vetoed
                )
                memory.reset_count = 0
                if memory.confirm_count >= self.confirm_frames:
                    memory.falling_started_at = timestamp
                    memory.state = (
                        AlarmState.CONFIRMED
                        if lying_evidence and self.lying_seconds <= 0.0
                        else AlarmState.FALLING
                    )
                elif memory.rule_count >= self.rule_rescue_frames:
                    memory.falling_started_at = timestamp
                    memory.state = AlarmState.CONFIRMED

        elif memory.state is AlarmState.SUSPECT:
            if vetoed:
                memory.state = AlarmState.NORMAL
                memory.confirm_count = 0
                memory.reset_count = 0
                memory.rule_count = 0
            elif probability >= self.confirm_threshold:
                memory.confirm_count += 1
                memory.reset_count = 0
                if memory.confirm_count >= self.confirm_frames:
                    memory.falling_started_at = timestamp
                    if lying_evidence and self.lying_seconds <= 0.0:
                        memory.state = AlarmState.CONFIRMED
                    elif (
                        low_reliability
                        and memory.confirm_count
                        >= self.low_reliability_confirm_frames
                    ):
                        memory.state = AlarmState.CONFIRMED
                    else:
                        memory.state = AlarmState.FALLING
            elif memory.rule_count >= self.rule_rescue_frames:
                memory.falling_started_at = timestamp
                memory.state = AlarmState.CONFIRMED
            elif probability < self.reset_threshold and not rule_rescue:
                memory.reset_count += 1
                if memory.reset_count >= self.reset_frames:
                    memory.state = AlarmState.NORMAL
                    memory.confirm_count = 0
                    memory.reset_count = 0
            else:
                memory.confirm_count = max(0, memory.confirm_count - 1)

        elif memory.state is AlarmState.FALLING:
            if probability >= self.confirm_threshold and not vetoed:
                memory.confirm_count += 1
            else:
                memory.confirm_count = max(0, memory.confirm_count - 1)
            if (
                lying_evidence
                and memory.falling_started_at is not None
                and timestamp - memory.falling_started_at >= self.lying_seconds
            ):
                memory.state = AlarmState.CONFIRMED
                memory.reset_count = 0
            elif (
                low_reliability
                and not vetoed
                and memory.confirm_count
                >= self.low_reliability_confirm_frames
            ):
                memory.state = AlarmState.CONFIRMED
                memory.reset_count = 0
            elif memory.rule_count >= self.rule_rescue_frames:
                memory.state = AlarmState.CONFIRMED
                memory.reset_count = 0
            elif (
                memory.falling_started_at is not None
                and timestamp - memory.falling_started_at
                > self.confirmation_timeout
            ):
                memory.state = AlarmState.NORMAL
                memory.confirm_count = 0
                memory.reset_count = 0
                memory.falling_started_at = None
                memory.rule_count = 0
            elif vetoed or (
                probability < self.reset_threshold
                and not lying_evidence
                and not rule_rescue
            ):
                memory.reset_count += 1
                if memory.reset_count >= self.reset_frames:
                    memory.state = AlarmState.NORMAL
                    memory.confirm_count = 0
                    memory.reset_count = 0
                    memory.falling_started_at = None
                    memory.rule_count = 0
            else:
                memory.reset_count = 0

        elif memory.state is AlarmState.CONFIRMED:
            if (
                not lying_evidence
                and probability < self.suspect_threshold
            ):
                memory.recovery_count += 1
                if memory.recovery_count >= self.recovery_frames:
                    memory.state = AlarmState.RECOVERED
                    memory.recovered_at = timestamp
                    memory.recovery_count = 0
            else:
                memory.recovery_count = 0

        elif memory.state is AlarmState.RECOVERED:
            if event_candidate:
                memory.state = AlarmState.SUSPECT
                memory.confirm_count = int(
                    probability >= self.confirm_threshold
                )
                memory.recovered_at = None
            elif (
                memory.recovered_at is not None
                and timestamp - memory.recovered_at >= self.recovery_seconds
            ):
                memory.state = AlarmState.NORMAL
                memory.falling_started_at = None
                memory.recovered_at = None

        return FallDecision(
            track_id=track_id,
            label=prediction.label,
            fall_probability=probability,
            state=memory.state,
            previous_state=previous_state,
            timestamp=float(timestamp),
        )
