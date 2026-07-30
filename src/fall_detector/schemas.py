from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class AlarmState(str, Enum):
    NORMAL = "normal"
    SUSPECT = "suspect"
    FALLING = "falling"
    CONFIRMED = "confirmed"
    RECOVERED = "recovered"


@dataclass(frozen=True, slots=True)
class AlarmEvent:
    event_id: str
    track_id: int
    started_at: float
    confirmed_at: float
    confidence: float
    modality: str
    clip_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "track_id": self.track_id,
            "started_at": round(self.started_at, 3),
            "confirmed_at": round(self.confirmed_at, 3),
            "confidence": round(self.confidence, 4),
            "modality": self.modality,
            "clip_path": self.clip_path,
        }


@dataclass(slots=True)
class PoseDetection:
    bbox: np.ndarray
    keypoints: np.ndarray
    score: float


@dataclass(slots=True)
class TrackedPose:
    track_id: int
    bbox: np.ndarray
    keypoints: np.ndarray
    score: float
    timestamp: float


@dataclass(slots=True)
class PoseFeature:
    track_id: int
    vector: np.ndarray
    timestamp: float
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def is_lying(self) -> bool:
        return bool(self.metrics.get("is_lying", 0.0) >= 0.5)


@dataclass(slots=True)
class TemporalPrediction:
    label: str
    fall_probability: float
    details: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class FallDecision:
    track_id: int
    label: str
    fall_probability: float
    state: AlarmState
    previous_state: AlarmState
    timestamp: float

    @property
    def state_changed(self) -> bool:
        return self.state != self.previous_state

    @property
    def alarm_triggered(self) -> bool:
        return self.state_changed and self.state is AlarmState.CONFIRMED


@dataclass(slots=True)
class FrameResult:
    tracked_poses: list[TrackedPose]
    decisions: list[FallDecision]
    inference_ms: float
    total_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
