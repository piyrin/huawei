from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from fall_detector.schemas import PoseDetection


class PoseBackend(ABC):
    @abstractmethod
    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        """Run pose inference on one BGR frame."""

    def infer_batch(
        self,
        frames: list[np.ndarray],
    ) -> list[list[PoseDetection]]:
        """Run ordered inference; backends may override this for batching."""
        return [self.infer(frame) for frame in frames]

    def close(self) -> None:
        """Release backend resources when needed."""
