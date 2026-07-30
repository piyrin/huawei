from __future__ import annotations

import os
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
        half: bool = False,
    ) -> None:
        project_root = Path(__file__).resolve().parents[3]
        config_root = project_root / "outputs" / ".ultralytics"
        config_root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_root))
        os.environ.setdefault(
            "MPLCONFIGDIR",
            str(project_root / "outputs" / ".matplotlib"),
        )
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
        self.half = bool(half and str(device).lower().startswith("cuda"))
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

    def _predict(self, source: Any) -> list[Any]:
        return self._model.predict(
            source=source,
            imgsz=self.image_size,
            conf=self.confidence,
            device=self.device,
            half=self.half,
            verbose=False,
        )

    def _decode_result(self, result: Any) -> list[PoseDetection]:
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

    def infer(self, frame: np.ndarray) -> list[PoseDetection]:
        results = self._predict(frame)
        if not results:
            return []
        return self._decode_result(results[0])

    def infer_batch(
        self,
        frames: list[np.ndarray],
    ) -> list[list[PoseDetection]]:
        if not frames:
            return []
        results = self._predict(frames)
        if len(results) != len(frames):
            raise RuntimeError(
                f"Pose batch returned {len(results)} results for {len(frames)} frames"
            )
        return [self._decode_result(result) for result in results]
