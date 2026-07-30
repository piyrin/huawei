from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline
from fall_detector.video_io import VideoReader


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rss_bytes() -> int | None:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return None


def _device_model() -> str:
    path = Path("/proc/device-tree/model")
    if path.is_file():
        return path.read_bytes().replace(b"\x00", b"").decode(
            "utf-8", errors="replace"
        )
    return platform.platform()


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(array.max()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark the complete RK3588 fall-detection algorithm."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument("--output", default="outputs/formal/rknn_benchmark.json")
    parser.add_argument("--warmup-frames", type=int, default=50)
    parser.add_argument("--measure-frames", type=int, default=1000)
    parser.add_argument("--allow-non-1080p", action="store_true")
    parser.add_argument(
        "--npu-memory-json",
        help=(
            "Optional JSON captured from RKNN_QUERY_MEM_SIZE. It must contain "
            "total_weight_size, total_internal_size and "
            "total_dma_allocated_size in bytes."
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.warmup_frames < 0 or args.measure_frames < 1:
        raise ValueError("Invalid warmup/measurement frame counts")
    model_path = Path(args.model)
    video_path = Path(args.video)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    config = load_config(args.config)
    config["runtime"]["backend"] = "rknn"
    config["runtime"]["device"] = "cpu"
    config["runtime"]["target"] = "rk3588"
    config["pose"]["model"] = str(model_path)

    reader = VideoReader(
        str(video_path),
        sample_fps=config["video"]["sample_fps"],
        directory_fps=config["video"].get("directory_fps", 25.0),
    )
    if (
        not args.allow_non_1080p
        and (reader.width < 1920 or reader.height < 1080)
    ):
        reader.close()
        raise ValueError(
            f"Native input is {reader.width}x{reader.height}; "
            "a genuine 1080P-or-higher source is required"
        )

    pipeline = build_pipeline(config)
    timings: dict[str, list[float]] = {
        "pose_backend": [],
        "algorithm_total": [],
        "infrared_preprocess": [],
        "pose_preprocess": [],
        "npu_inference": [],
        "pose_postprocess": [],
    }
    rss_before = _rss_bytes()
    rss_peak = rss_before
    measured = 0
    seen = 0
    try:
        for _, timestamp, frame in reader:
            result = pipeline.process_frame(frame, timestamp)
            seen += 1
            current_rss = _rss_bytes()
            if current_rss is not None:
                rss_peak = (
                    current_rss
                    if rss_peak is None
                    else max(rss_peak, current_rss)
                )
            if seen <= args.warmup_frames:
                continue
            pose_stages = result.metadata.get("pose_timings_ms", {})
            timings["pose_backend"].append(result.inference_ms)
            timings["algorithm_total"].append(result.total_ms)
            timings["infrared_preprocess"].append(
                float(result.metadata.get("preprocessing_ms", 0.0))
            )
            timings["pose_preprocess"].append(
                float(pose_stages.get("preprocess", 0.0))
            )
            timings["npu_inference"].append(
                float(pose_stages.get("npu_inference", 0.0))
            )
            timings["pose_postprocess"].append(
                float(pose_stages.get("postprocess", 0.0))
            )
            measured += 1
            if measured >= args.measure_frames:
                break
    finally:
        reader.close()
        runtime_metadata = getattr(
            pipeline.pose_backend, "runtime_metadata", lambda: {}
        )()
        pipeline.close()

    if measured < args.measure_frames:
        raise RuntimeError(
            f"Video yielded only {measured} measured frames; "
            f"{args.measure_frames} are required"
        )

    memory_report = None
    if args.npu_memory_json:
        memory_report = json.loads(
            Path(args.npu_memory_json).read_text(encoding="utf-8")
        )
    model_bytes = model_path.stat().st_size
    total_npu_memory = None
    if memory_report:
        total_npu_memory = sum(
            int(memory_report.get(key, 0))
            for key in (
                "total_weight_size",
                "total_internal_size",
                "total_dma_allocated_size",
            )
        )
    report = {
        "status": "verified_board_run",
        "device": {
            "model": _device_model(),
            "platform": platform.platform(),
            "python": sys.version,
            "processor": platform.processor(),
            "runtime": runtime_metadata,
        },
        "input": {
            "path": str(video_path.resolve()),
            "width": reader.width,
            "height": reader.height,
            "native_1080p_or_higher": reader.width >= 1920 and reader.height >= 1080,
            "sample_fps": reader.output_fps,
        },
        "measurement": {
            "warmup_frames": args.warmup_frames,
            "measured_frames": measured,
            "stages_ms": {
                name: _summary(values) for name, values in timings.items()
            },
        },
        "storage": {
            "rknn_model_bytes": model_bytes,
            "rknn_model_sha256": _sha256(model_path),
            "npu_query": memory_report,
            "npu_total_allocated_bytes": total_npu_memory,
            "rss_before_bytes": rss_before,
            "rss_peak_bytes": rss_peak,
            "rss_increment_bytes": (
                None
                if rss_before is None or rss_peak is None
                else rss_peak - rss_before
            ),
        },
        "gates": {
            "algorithm_p95_le_100ms": (
                _summary(timings["algorithm_total"])["p95"] <= 100.0
            ),
            "rknn_model_le_20mib": model_bytes <= 20 * 1024 * 1024,
            "npu_total_le_20mib": (
                None
                if total_npu_memory is None
                else total_npu_memory <= 20 * 1024 * 1024
            ),
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["gates"], ensure_ascii=False, indent=2))
    print(f"Report written to: {destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
