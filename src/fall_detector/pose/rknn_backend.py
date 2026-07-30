from __future__ import annotations

from pathlib import Path

import numpy as np

from fall_detector.pose.base import PoseBackend
from fall_detector.schemas import PoseDetection


class RknnPoseBackend(PoseBackend):
    """
    RKNN runtime boundary.

    The RKNN model output layout depends on the exact Rockchip export graph.
    This class validates runtime availability but intentionally refuses to
    guess a decoder. Add the decoder after the exported tensor layout has
    been verified on the target board.
    """

    def __init__(self, model_path: str | Path, target: str = "rk3588") -> None:
        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise RuntimeError(
                "rknn-toolkit-lite2 is required on the Rockchip target device"
            ) from exc

        self._runtime = RKNNLite()
        self.model_path = str(model_path)
        self.target = target

        load_code = self._runtime.load_rknn(self.model_path)
        if load_code != 0:
            raise RuntimeError(f"Failed to load RKNN model: {self.model_path}")
        init_code = self._runtime.init_runtime()
        if init_code != 0:
            raise RuntimeError(f"Failed to initialize RKNN runtime: {init_code}")

    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        raise NotImplementedError(
            "RKNN tensor decoding must be implemented after verifying the "
            "exported YOLOv8-pose output layout on the target board."
        )

    def close(self) -> None:
        self._runtime.release()
