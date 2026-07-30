from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import group_by_video, read_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile video resolutions, frame rates and durations."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sample-videos", type=int, default=200)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    grouped = list(group_by_video(read_manifest(args.manifest)).items())
    if args.sample_videos < 1:
        selected = grouped
    elif len(grouped) <= args.sample_videos:
        selected = grouped
    else:
        indices = np.linspace(
            0,
            len(grouped) - 1,
            args.sample_videos,
        ).round().astype(int)
        selected = [grouped[index] for index in sorted(set(indices.tolist()))]

    resolutions: Counter[str] = Counter()
    frame_rates: list[float] = []
    durations: list[float] = []
    failures: list[str] = []
    for (_, video_path), _ in selected:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            failures.append(str(video_path))
            continue
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        resolutions[f"{width}x{height}"] += 1
        if fps > 0:
            frame_rates.append(fps)
            durations.append(frames / fps)

    report = {
        "manifest": str(Path(args.manifest).resolve()),
        "videos_total": len(grouped),
        "videos_profiled": len(selected),
        "failures": failures,
        "resolutions": dict(resolutions.most_common()),
        "fps": {
            "minimum": min(frame_rates) if frame_rates else None,
            "median": float(np.median(frame_rates)) if frame_rates else None,
            "maximum": max(frame_rates) if frame_rates else None,
        },
        "duration_seconds": {
            "minimum": min(durations) if durations else None,
            "median": float(np.median(durations)) if durations else None,
            "maximum": max(durations) if durations else None,
            "sample_total": sum(durations),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
