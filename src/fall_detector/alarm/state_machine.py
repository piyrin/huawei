from __future__ import annotations

from dataclasses import dataclass

from fall_detector.schemas import AlarmState, FallDecision, TemporalPrediction


@dataclass(slots=True)
class _AlarmMemory:
    state: AlarmState = AlarmState.NORMAL
    confirm_count: int = 0
    reset_count: int = 0
    recovery_count: int = 0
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
        recovery_frames: int = 6,
        recovery_seconds: float = 1.00,
    ) -> None:
        self.suspect_threshold = float(suspect_threshold)
        self.confirm_threshold = float(confirm_threshold)
        self.reset_threshold = float(reset_threshold)
        self.confirm_frames = int(confirm_frames)
        self.reset_frames = int(reset_frames)
        self.lying_seconds = float(lying_seconds)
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
        probability = float(prediction.fall_probability)

        if memory.state is AlarmState.NORMAL:
            if probability >= self.suspect_threshold:
                memory.state = AlarmState.SUSPECT
                memory.confirm_count = int(
                    probability >= self.confirm_threshold
                )
                memory.reset_count = 0
                if memory.confirm_count >= self.confirm_frames:
                    memory.falling_started_at = timestamp
                    memory.state = (
                        AlarmState.CONFIRMED
                        if is_lying and self.lying_seconds <= 0.0
                        else AlarmState.FALLING
                    )

        elif memory.state is AlarmState.SUSPECT:
            if probability >= self.confirm_threshold:
                memory.confirm_count += 1
                memory.reset_count = 0
                if memory.confirm_count >= self.confirm_frames:
                    memory.falling_started_at = timestamp
                    memory.state = (
                        AlarmState.CONFIRMED
                        if is_lying and self.lying_seconds <= 0.0
                        else AlarmState.FALLING
                    )
            elif probability < self.reset_threshold:
                memory.reset_count += 1
                if memory.reset_count >= self.reset_frames:
                    memory.state = AlarmState.NORMAL
                    memory.confirm_count = 0
                    memory.reset_count = 0
            else:
                memory.confirm_count = max(0, memory.confirm_count - 1)

        elif memory.state is AlarmState.FALLING:
            if (
                is_lying
                and memory.falling_started_at is not None
                and timestamp - memory.falling_started_at >= self.lying_seconds
            ):
                memory.state = AlarmState.CONFIRMED
                memory.reset_count = 0
            elif probability < self.reset_threshold and not is_lying:
                memory.reset_count += 1
                if memory.reset_count >= self.reset_frames:
                    memory.state = AlarmState.NORMAL
                    memory.confirm_count = 0
                    memory.reset_count = 0
                    memory.falling_started_at = None
            else:
                memory.reset_count = 0

        elif memory.state is AlarmState.CONFIRMED:
            if not is_lying and probability < self.suspect_threshold:
                memory.recovery_count += 1
                if memory.recovery_count >= self.recovery_frames:
                    memory.state = AlarmState.RECOVERED
                    memory.recovered_at = timestamp
                    memory.recovery_count = 0
            else:
                memory.recovery_count = 0

        elif memory.state is AlarmState.RECOVERED:
            if probability >= self.suspect_threshold:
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
