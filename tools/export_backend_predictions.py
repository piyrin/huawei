from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline
from fall_detector.schemas import FallDecision, TrackedPose
from fall_detector.video_io import VideoReader


def _primary_pose(poses: list[TrackedPose]) -> TrackedPose | None:
    if not poses:
        return None
    return max(
        poses,
        key=lambda pose: float(
            max(0.0, pose.bbox[2] - pose.bbox[0])
            * max(0.0, pose.bbox[3] - pose.bbox[1])
        ),
    )


def _decision_for(
    pose: TrackedPose | None,
    decisions: list[FallDecision],
) -> FallDecision | None:
    if pose is None:
        return None
    return next(
        (item for item in decisions if item.track_id == pose.track_id),
        None,
    )


def _record(
    frame_index: int,
    timestamp: float,
    frame: np.ndarray,
    pose: TrackedPose | None,
    decision: FallDecision | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "frame_index": int(frame_index),
        "timestamp": round(float(timestamp), 6),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "pose_valid": pose is not None,
        "label": decision.label if decision is not None else None,
    }
    if pose is not None:
        payload.update(
            {
                "track_id": int(pose.track_id),
                "score": float(pose.score),
                "bbox": np.asarray(pose.bbox, dtype=float).round(5).tolist(),
                "keypoints": (
                    np.asarray(pose.keypoints, dtype=float)
                    .round(5)
                    .tolist()
                ),
            }
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export comparable per-frame predictions from one backend."
    )
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--backend",
        choices=("ultralytics", "onnx", "rknn"),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.frames < 1:
        raise ValueError("--frames must be positive")
    config = deepcopy(load_config(args.config))
    config["runtime"]["backend"] = args.backend
    config["runtime"]["device"] = args.device
    config["pose"]["model"] = args.model
    if args.image_size is not None:
        config["pose"]["image_size"] = int(args.image_size)

    pipeline = build_pipeline(config)
    reader = VideoReader(
        args.input,
        sample_fps=config["video"]["sample_fps"],
        directory_fps=config["video"].get("directory_fps", 25.0),
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with destination.open("w", encoding="utf-8") as handle:
            for frame_index, timestamp, frame in reader:
                result = pipeline.process_frame(frame, timestamp)
                pose = _primary_pose(result.tracked_poses)
                decision = _decision_for(pose, result.decisions)
                handle.write(
                    json.dumps(
                        _record(
                            frame_index,
                            timestamp,
                            frame,
                            pose,
                            decision,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
                if count >= args.frames:
                    break
    finally:
        reader.close()
        pipeline.close()
    if count < args.frames:
        raise RuntimeError(
            f"Input ended after {count} sampled frames; expected {args.frames}"
        )
    print(
        json.dumps(
            {
                "backend": args.backend,
                "frames": count,
                "output": str(destination.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
