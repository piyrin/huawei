"""Core package for the fall-detection MVP."""

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline, build_pose_backend
from fall_detector.pipeline import FallDetectionPipeline

__all__ = [
    "FallDetectionPipeline",
    "build_pipeline",
    "build_pose_backend",
    "load_config",
]
