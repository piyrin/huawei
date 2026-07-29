from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = PROJECT_ROOT / "outputs" / ".matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
YOLO_CONFIG = PROJECT_ROOT / "outputs" / ".ultralytics"
YOLO_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.temporal.tcn import LightweightTCN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure pose and temporal model parameter/file sizes."
    )
    parser.add_argument(
        "--pose",
        default="models/pose/yolov8n-pose.pt",
    )
    parser.add_argument(
        "--temporal",
        default="models/temporal/tcn.pt",
    )
    parser.add_argument(
        "--temporal-onnx",
        default="models/temporal/tcn.onnx",
    )
    parser.add_argument(
        "--pose-onnx",
        default="models/pose/yolov8n-pose.onnx",
    )
    parser.add_argument(
        "--output",
        default="outputs/formal/model_profile.json",
    )
    return parser


def _mib(value: int) -> float:
    return value / (1024.0**2)


def _file_mib(path: Path) -> float | None:
    return _mib(path.stat().st_size) if path.is_file() else None


def main() -> int:
    args = build_parser().parse_args()
    pose_path = Path(args.pose)
    temporal_path = Path(args.temporal)
    if not pose_path.is_file():
        raise FileNotFoundError(pose_path)
    if not temporal_path.is_file():
        raise FileNotFoundError(temporal_path)

    from ultralytics import YOLO

    pose_model = YOLO(str(pose_path)).model
    pose_parameters = sum(parameter.numel() for parameter in pose_model.parameters())
    checkpoint = torch.load(temporal_path, map_location="cpu", weights_only=True)
    settings = checkpoint["model_config"]
    temporal_model = LightweightTCN(
        input_features=int(settings["input_features"]),
        channels=int(settings["channels"]),
        classes=len(checkpoint["labels"]),
        dropout=float(settings["dropout"]),
        pooling=str(settings.get("pooling", "mean")),
    )
    temporal_model.load_state_dict(checkpoint["state_dict"])
    temporal_parameters = sum(
        parameter.numel() for parameter in temporal_model.parameters()
    )
    total_parameters = pose_parameters + temporal_parameters
    pose_artifact = _file_mib(pose_path)
    temporal_artifact = _file_mib(temporal_path)
    payload = {
        "pose": {
            "path": str(pose_path.resolve()),
            "parameters": int(pose_parameters),
            "fp32_mib": _mib(pose_parameters * 4),
            "artifact_mib": pose_artifact,
            "onnx_mib": _file_mib(Path(args.pose_onnx)),
        },
        "temporal": {
            "path": str(temporal_path.resolve()),
            "parameters": int(temporal_parameters),
            "fp32_mib": _mib(temporal_parameters * 4),
            "artifact_mib": temporal_artifact,
            "onnx_mib": _file_mib(Path(args.temporal_onnx)),
        },
        "combined": {
            "parameters": int(total_parameters),
            "fp32_mib": _mib(total_parameters * 4),
            "artifact_mib": (
                None
                if pose_artifact is None or temporal_artifact is None
                else pose_artifact + temporal_artifact
            ),
        },
        "limits": {
            "parameters_lt_20m": total_parameters < 20_000_000,
            "fp32_lt_80mib": _mib(total_parameters * 4) < 80.0,
            "artifact_lt_80mib": (
                pose_artifact is not None
                and temporal_artifact is not None
                and pose_artifact + temporal_artifact < 80.0
            ),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
