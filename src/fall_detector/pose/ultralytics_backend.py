from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fall_detector.pose.base import PoseBackend
from fall_detector.schemas import PoseDetection


class UltralyticsPoseBackend(PoseBackend):
    def __init__(
        self,
        model_path: str | Path,
        image_size: int = 512,
        confidence: float = 0.35,
        device: str = "cpu",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is required for this backend. "
                "Install project dependencies with: pip install -r requirements.txt"
            ) from exc

        self.model_path = str(model_path)
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.device = device
        self._model: Any = YOLO(self.model_path)

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if value is None:
            return np.empty((0,), dtype=np.float32)
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value, dtype=np.float32)

    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        results = self._model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        if result.boxes is None or result.keypoints is None:
            return []

        boxes = self._to_numpy(result.boxes.xyxy)
        scores = self._to_numpy(result.boxes.conf).reshape(-1)
        keypoints = self._to_numpy(result.keypoints.data)

        count = min(len(boxes), len(scores), len(keypoints))
        detections: list[PoseDetection] = []
        for index in range(count):
            points = keypoints[index]
            if points.ndim != 2 or points.shape[1] < 2:
                continue
            if points.shape[1] == 2:
                points = np.column_stack(
                    [points, np.ones((points.shape[0],), dtype=np.float32)]
                )
            detections.append(
                PoseDetection(
                    bbox=boxes[index].astype(np.float32, copy=True),
                    keypoints=points[:, :3].astype(np.float32, copy=True),
                    score=float(scores[index]),
                )
            )
        return detections
