from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline
from fall_detector.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark end-to-end inference on a source video."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument("--devices", default="cpu,cuda:0")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override pose.half for Ultralytics CUDA benchmarking",
    )
    parser.add_argument(
        "--output",
        default="outputs/pipeline_benchmark.json",
    )
    parser.add_argument(
        "--source-note",
        default="",
        help="Provenance note, e.g. native 1080P or 720P regression clip upscaled",
    )
    return parser


def _percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
    }


def main() -> int:
    args = build_parser().parse_args()
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()

    base_config = load_config(args.config)
    if args.half is not None:
        base_config["pose"]["half"] = args.half
    results: dict[str, object] = {
        "source": str(Path(args.source).resolve()),
        "source_resolution": [width, height],
        "source_fps": fps,
        "source_note": args.source_note,
        "algorithm_input_size": int(base_config["pose"]["image_size"]),
        "half_precision": bool(base_config["pose"].get("half", False)),
        "timing_scope": (
            "pre-decoded BGR frame through pose, tracking, 60D features, "
            "TCN and state machine; excludes video decode, display and I/O"
        ),
        "devices": {},
    }
    requested_devices = [
        item.strip() for item in args.devices.split(",") if item.strip()
    ]
    for device in requested_devices:
        if device.startswith("cuda") and not torch.cuda.is_available():
            results["devices"][device] = {
                "status": "unavailable",
                "reason": "torch.cuda.is_available() is false",
            }
            continue
        config = copy.deepcopy(base_config)
        config["runtime"]["device"] = device
        pipeline = build_pipeline(config)
        inference_values: list[float] = []
        total_values: list[float] = []
        processed = 0
        reader = VideoReader(
            str(args.source),
            sample_fps=config["video"]["sample_fps"],
        )
        try:
            for _, timestamp, frame in reader:
                result = pipeline.process_frame(frame, timestamp)
                if processed >= args.warmup_frames:
                    inference_values.append(result.inference_ms)
                    total_values.append(result.total_ms)
                processed += 1
                if processed >= args.max_frames:
                    break
        finally:
            reader.close()
            pipeline.close()
        if not total_values:
            raise RuntimeError("No benchmark frames remained after warmup")
        results["devices"][device] = {
            "status": "measured",
            "frames": len(total_values),
            "inference": _percentiles(inference_values),
            "end_to_end": _percentiles(total_values),
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
