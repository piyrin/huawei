from __future__ import annotations

from pathlib import Path

from fall_detector.pose.ultralytics_backend import UltralyticsPoseBackend


class OnnxPoseBackend(UltralyticsPoseBackend):
    """Load an Ultralytics-exported ONNX pose model through its public API."""

    def __init__(
        self,
        model_path: str | Path,
        image_size: int = 512,
        confidence: float = 0.35,
        device: str = "cpu",
    ) -> None:
        if Path(model_path).suffix.lower() != ".onnx":
            raise ValueError("OnnxPoseBackend expects a .onnx model")
        super().__init__(
            model_path=model_path,
            image_size=image_size,
            confidence=confidence,
            device=device,
        )
