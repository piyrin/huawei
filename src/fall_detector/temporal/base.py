from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from fall_detector.schemas import PoseFeature, TemporalPrediction


class TemporalModel(ABC):
    @abstractmethod
    def predict(
        self,
        sequence: Sequence[PoseFeature],
    ) -> TemporalPrediction:
        """Predict a fall probability from one tracked-person sequence."""
