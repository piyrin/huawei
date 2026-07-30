from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "runtime": {"backend": "ultralytics", "device": "cpu"},
    "pose": {
        "model": "models/pose/yolov8n-pose.pt",
        "image_size": 512,
        "confidence": 0.35,
        "half": False,
    },
    "video": {"sample_fps": 12, "modality": "auto", "ir_colormap": "inferno"},
    "tracking": {"iou_threshold": 0.30, "max_missing_frames": 8},
    "features": {
        "keypoint_confidence": 0.25,
        "lying_aspect_ratio": 1.15,
        "lying_torso_angle": 60.0,
    },
    "temporal": {"type": "rule", "window_size": 32, "minimum_frames": 8},
    "alarm": {
        "suspect_threshold": 0.50,
        "confirm_threshold": 0.68,
        "reset_threshold": 0.30,
        "confirm_frames": 3,
        "reset_frames": 5,
        "lying_seconds": 0.80,
        "recovery_frames": 6,
        "recovery_seconds": 1.00,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _validate(config: dict[str, Any]) -> None:
    if int(config["pose"]["image_size"]) <= 0:
        raise ValueError("pose.image_size must be positive")
    if not 0.0 <= float(config["pose"]["confidence"]) <= 1.0:
        raise ValueError("pose.confidence must be between 0 and 1")
    if int(config["temporal"]["window_size"]) < 2:
        raise ValueError("temporal.window_size must be at least 2")
    if int(config["temporal"]["minimum_frames"]) > int(
        config["temporal"]["window_size"]
    ):
        raise ValueError("temporal.minimum_frames cannot exceed window_size")
    if float(config["alarm"]["confirm_threshold"]) < float(
        config["alarm"]["suspect_threshold"]
    ):
        raise ValueError("alarm.confirm_threshold must be >= suspect_threshold")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Configuration root must be a mapping")

    config = _deep_merge(DEFAULT_CONFIG, loaded)
    _validate(config)
    return config
