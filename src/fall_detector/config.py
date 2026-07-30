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
        "profiles": {},
    },
    "video": {"sample_fps": 12, "modality": "rgb", "directory_fps": 25.0},
    "infrared": {
        "strategy": "percentile",
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "profiles": {},
    },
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
        "lying_probability_threshold": 0.50,
        "landing_probability_threshold": 0.50,
        "confirmation_timeout": 1.50,
        "adl_veto_threshold": 0.75,
        "high_confidence_threshold": 0.92,
        "rule_rescue_threshold": 0.78,
        "dynamic_rescue_threshold": 0.72,
        "rule_rescue_frames": 2,
        "low_reliability_threshold": 0.45,
        "low_reliability_confirm_frames": 2,
        "recovery_frames": 6,
        "recovery_seconds": 1.00,
        "profiles": {},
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
    from fall_detector.dataset import normalize_modality
    from fall_detector.infrared import INFRARED_STRATEGIES

    modality = normalize_modality(
        str(config["video"].get("modality", "rgb"))
    )

    def merged_profile(name: str, selected: str) -> dict[str, Any]:
        section = {
            key: value
            for key, value in config[name].items()
            if key != "profiles"
        }
        profiles = config[name].get("profiles", {})
        if profiles and not isinstance(profiles, dict):
            raise ValueError(f"{name}.profiles must be a mapping")
        profile = profiles.get(selected, {}) if profiles else {}
        if profile and not isinstance(profile, dict):
            raise ValueError(f"{name}.profiles.{selected} must be a mapping")
        return _deep_merge(section, profile)

    pose = merged_profile("pose", modality)
    if int(pose["image_size"]) <= 0:
        raise ValueError("pose.image_size must be positive")
    if not 0.0 <= float(pose["confidence"]) <= 1.0:
        raise ValueError("pose.confidence must be between 0 and 1")
    if int(config["temporal"]["window_size"]) < 2:
        raise ValueError("temporal.window_size must be at least 2")
    if int(config["temporal"]["minimum_frames"]) > int(
        config["temporal"]["window_size"]
    ):
        raise ValueError("temporal.minimum_frames cannot exceed window_size")
    alarm = merged_profile("alarm", modality)
    if float(alarm["confirm_threshold"]) < float(
        alarm["suspect_threshold"]
    ):
        raise ValueError("alarm.confirm_threshold must be >= suspect_threshold")
    for key in (
        "lying_probability_threshold",
        "landing_probability_threshold",
        "adl_veto_threshold",
        "high_confidence_threshold",
        "rule_rescue_threshold",
        "dynamic_rescue_threshold",
        "low_reliability_threshold",
    ):
        if not 0.0 <= float(alarm[key]) <= 1.0:
            raise ValueError(f"alarm.{key} must be between 0 and 1")
    if float(alarm["confirmation_timeout"]) < float(
        alarm["lying_seconds"]
    ):
        raise ValueError(
            "alarm.confirmation_timeout must be >= lying_seconds"
        )
    if int(alarm["rule_rescue_frames"]) < 1:
        raise ValueError("alarm.rule_rescue_frames must be positive")
    if int(alarm["low_reliability_confirm_frames"]) < 1:
        raise ValueError(
            "alarm.low_reliability_confirm_frames must be positive"
        )

    infrared = merged_profile("infrared", modality)
    if str(infrared["strategy"]) not in INFRARED_STRATEGIES:
        raise ValueError(
            f"infrared.strategy must be one of {INFRARED_STRATEGIES}"
        )


def modality_profile(
    config: dict[str, Any],
    section: str,
    modality: str,
) -> dict[str, Any]:
    """Resolve a modality override while removing the profiles container."""

    base = {
        key: value
        for key, value in config[section].items()
        if key != "profiles"
    }
    profiles = config[section].get("profiles", {})
    return _deep_merge(base, profiles.get(modality, {}))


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
