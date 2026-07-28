from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pose_backend
from fall_detector.features import PoseFeatureExtractor
from fall_detector.tracking import IoUTracker
from fall_detector.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache tracked pose features for every video in a manifest."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--max-videos", type=int)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    backend = build_pose_backend(config)
    tracker = IoUTracker(**config["tracking"])
    extractor = PoseFeatureExtractor(**config["features"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    if args.max_videos is not None:
        records = records[: args.max_videos]

    saved = 0
    try:
        for video_index, record in enumerate(records):
            video_path = data_root / record["video_path"]
            tracker.reset()
            extractor.reset()
            track_features: dict[int, list[np.ndarray]] = defaultdict(list)
            track_timestamps: dict[int, list[float]] = defaultdict(list)

            reader = VideoReader(
                str(video_path),
                sample_fps=config["video"]["sample_fps"],
            )
            try:
                for _, timestamp, frame in reader:
                    detections = backend.infer(frame)
                    tracked = tracker.update(detections, timestamp)
                    for pose in tracked:
                        feature = extractor.extract(pose, frame.shape)
                        track_features[pose.track_id].append(feature.vector)
                        track_timestamps[pose.track_id].append(timestamp)
            finally:
                reader.close()

            stem = f"{video_index:05d}_{video_path.stem}"
            for track_id, features in track_features.items():
                if not features:
                    continue
                destination = output_dir / f"{stem}_track{track_id}.npz"
                np.savez_compressed(
                    destination,
                    features=np.stack(features).astype(np.float32),
                    timestamps=np.asarray(
                        track_timestamps[track_id], dtype=np.float32
                    ),
                    label=np.asarray(record.get("action", "unknown")),
                    split=np.asarray(record.get("split", "train")),
                    video_path=np.asarray(record["video_path"]),
                    track_id=np.asarray(track_id, dtype=np.int32),
                )
                saved += 1
            print(
                f"[{video_index + 1}/{len(records)}] "
                f"{video_path.name}: {len(track_features)} tracks"
            )
    finally:
        backend.close()

    print(f"Saved {saved} track feature files to {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
