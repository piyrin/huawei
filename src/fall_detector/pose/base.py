from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from fall_detector.schemas import PoseDetection


class PoseBackend(ABC):
    @abstractmethod
    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        """Run pose inference on one BGR frame."""

    def close(self) -> None:
        """Release backend resources when needed."""
