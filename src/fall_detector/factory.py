from __future__ import annotations

from typing import Any

from fall_detector.alarm import FallStateMachine
from fall_detector.config import modality_profile
from fall_detector.dataset import normalize_modality
from fall_detector.features import PoseFeatureExtractor
from fall_detector.ir_preprocess import InfraredPreprocessor
from fall_detector.pipeline import FallDetectionPipeline
from fall_detector.infrared import InfraredPreprocessor
from fall_detector.pose import (
    OnnxPoseBackend,
    RknnPoseBackend,
    UltralyticsPoseBackend,
)
from fall_detector.temporal import RuleTemporalModel, TCNTemporalModel
from fall_detector.tracking import IoUTracker


def build_pose_backend(
    config: dict[str, Any],
    modality: str | None = None,
):
    selected_modality = normalize_modality(
        modality or str(config["video"].get("modality", "rgb"))
    )
    pose_config = modality_profile(config, "pose", selected_modality)
    runtime_config = config["runtime"]
    backend_name = str(runtime_config["backend"]).lower()
    shared_arguments = {
        "model_path": pose_config["model"],
        "image_size": pose_config["image_size"],
        "confidence": pose_config["confidence"],
        "device": runtime_config["device"],
    }

    if backend_name == "ultralytics":
        return UltralyticsPoseBackend(
            **shared_arguments,
            half=bool(pose_config.get("half", False)),
        )
    if backend_name == "onnx":
        return OnnxPoseBackend(**shared_arguments)
    if backend_name == "rknn":
        return RknnPoseBackend(
            model_path=pose_config["model"],
            image_size=pose_config["image_size"],
            confidence=pose_config["confidence"],
            target=str(runtime_config.get("target", "rk3588")),
        )
    raise ValueError(f"Unsupported runtime backend: {backend_name}")


def build_preprocessor(config: dict[str, Any]) -> InfraredPreprocessor | None:
    """Build an IR preprocessor from the video config section."""
    video_config = config.get("video", {})
    modality = str(video_config.get("modality", "auto")).lower().strip()
    if modality == "rgb":
        return None
    colormap = str(video_config.get("ir_colormap", "inferno")).lower().strip()
    return InfraredPreprocessor(modality=modality, colormap=colormap)


def build_pipeline(config: dict[str, Any]) -> FallDetectionPipeline:
    modality = normalize_modality(
        str(config["video"].get("modality", "rgb"))
    )
    temporal_config = config["temporal"]
    temporal_type = str(temporal_config["type"]).lower()
    if temporal_type == "rule":
        temporal_model = RuleTemporalModel(
            minimum_frames=temporal_config["minimum_frames"]
        )
    elif temporal_type == "tcn":
        checkpoint = temporal_config.get("model")
        if not checkpoint:
            raise ValueError("temporal.model is required when type is tcn")
        temporal_model = TCNTemporalModel(
            checkpoint=checkpoint,
            labels=temporal_config.get("labels"),
            fall_label=temporal_config.get("fall_label", "fall"),
            device=config["runtime"]["device"],
            minimum_frames=temporal_config["minimum_frames"],
        )
    else:
        raise ValueError(f"Unsupported temporal model: {temporal_type}")

    return FallDetectionPipeline(
        pose_backend=build_pose_backend(config, modality),
        tracker=IoUTracker(**config["tracking"]),
        feature_extractor=PoseFeatureExtractor(**config["features"]),
        temporal_model=temporal_model,
        state_machine=FallStateMachine(
            **modality_profile(config, "alarm", modality)
        ),
        window_size=temporal_config["window_size"],
        frame_preprocessor=InfraredPreprocessor(
            modality=modality,
            **modality_profile(config, "infrared", modality),
        ),
    )
