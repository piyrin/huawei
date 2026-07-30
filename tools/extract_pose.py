from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.augmentation import FRAME_VARIANTS, augment_frame
from fall_detector.config import load_config, modality_profile
from fall_detector.dataset import (
    ManifestRecord,
    group_by_video,
    label_at_time,
    normalize_modality,
    read_manifest,
    validate_manifest,
)
from fall_detector.factory import build_pose_backend
from fall_detector.features import PoseFeatureExtractor
from fall_detector.infrared import preprocess_infrared_frame
from fall_detector.tracking import IoUTracker
from fall_detector.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache one dominant tracked pose sequence per video."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--pose-batch-size",
        type=int,
        default=16,
        help="Number of sampled frames per GPU pose-inference call",
    )
    parser.add_argument("--max-interpolation-gap", type=int, default=4)
    parser.add_argument("--minimum-coverage", type=float, default=0.70)
    parser.add_argument(
        "--motion-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override features.motion_enabled so a real 68-feature cache can "
            "be extracted from frames instead of padding a 60-feature cache."
        ),
    )
    parser.add_argument(
        "--motion-roi-size",
        type=int,
        help="Override features.motion_roi_size for the 68-feature branch.",
    )
    parser.add_argument("--augment-train-copies", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cache files that already exist so long extractions can resume",
    )
    parser.add_argument(
        "--eval-variants",
        default="",
        help="Comma-separated variants for val/test, e.g. grayscale,low_light",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--rejection-log",
        default="outputs/data_rejections.jsonl",
    )
    return parser


def _interpolate_short_gaps(
    features: np.ndarray,
    valid: np.ndarray,
    max_gap: int,
) -> tuple[np.ndarray, np.ndarray]:
    output = features.copy()
    output_valid = valid.copy()
    known = np.flatnonzero(valid)
    for left, right in zip(known[:-1], known[1:], strict=True):
        gap = int(right - left - 1)
        if gap <= 0 or gap > max_gap:
            continue
        for offset in range(1, gap + 1):
            weight = offset / (gap + 1)
            output[left + offset] = (
                output[left] * (1.0 - weight) + output[right] * weight
            )
            output_valid[left + offset] = True
    output[~output_valid] = 0.0
    return output, output_valid


def _stable_seed(text: str, base_seed: int) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "little") + base_seed) % (2**32)


def _variants_for_video(
    split: str,
    key: str,
    train_copies: int,
    eval_variants: list[str],
    seed: int,
) -> list[str]:
    variants = ["original"]
    if split == "train" and train_copies > 0:
        rng = np.random.default_rng(_stable_seed(key, seed))
        variants.extend(
            str(item)
            for item in rng.choice(
                FRAME_VARIANTS,
                size=train_copies,
                replace=train_copies > len(FRAME_VARIANTS),
            )
        )
    elif split in {"val", "test"}:
        variants.extend(eval_variants)
    return variants


def _extract_variant(
    *,
    backend,
    tracker: IoUTracker,
    extractor: PoseFeatureExtractor,
    video_path: Path,
    records: list[ManifestRecord],
    variant: str,
    sample_fps: float,
    max_interpolation_gap: int,
    pose_batch_size: int,
    seed: int,
    modality: str,
    infrared_config: dict[str, object],
) -> dict[str, np.ndarray | float | int | str]:
    tracker.reset()
    extractor.reset()
    rng = np.random.default_rng(
        _stable_seed(f"{video_path}:{variant}", seed)
    )
    timestamps: list[float] = []
    track_features: dict[int, dict[int, np.ndarray]] = defaultdict(dict)

    if pose_batch_size < 1:
        raise ValueError("pose_batch_size must be at least 1")

    def process_batch(
        frames: list[np.ndarray],
        batch_timestamps: list[float],
        first_frame_index: int,
    ) -> None:
        detections_batch = backend.infer_batch(frames)
        for offset, (transformed, timestamp, detections) in enumerate(
            zip(frames, batch_timestamps, detections_batch, strict=True)
        ):
            frame_index = first_frame_index + offset
            tracked = tracker.update(detections, timestamp)
            for pose in tracked:
                feature = extractor.extract(pose, transformed)
                track_features[pose.track_id][frame_index] = feature.vector

    reader = VideoReader(
        str(video_path),
        sample_fps=sample_fps,
        directory_fps=float(infrared_config.get("directory_fps", 25.0)),
    )
    batch_frames: list[np.ndarray] = []
    batch_timestamps: list[float] = []
    batch_start_index = 0
    try:
        for frame_index, (_, timestamp, frame) in enumerate(reader):
            prepared = preprocess_infrared_frame(
                frame,
                modality=modality,
                strategy=str(infrared_config.get("strategy", "percentile")),
                clahe_clip_limit=float(
                    infrared_config.get("clahe_clip_limit", 2.0)
                ),
                clahe_grid_size=int(
                    infrared_config.get("clahe_grid_size", 8)
                ),
            )
            transformed = augment_frame(prepared, variant, rng)
            timestamps.append(float(timestamp))
            if not batch_frames:
                batch_start_index = frame_index
            batch_frames.append(transformed)
            batch_timestamps.append(float(timestamp))
            if len(batch_frames) >= pose_batch_size:
                process_batch(batch_frames, batch_timestamps, batch_start_index)
                batch_frames = []
                batch_timestamps = []
        if batch_frames:
            process_batch(batch_frames, batch_timestamps, batch_start_index)
    finally:
        reader.close()

    if not timestamps or not track_features:
        raise RuntimeError("no_pose_track")
    dominant_track, values = max(
        track_features.items(),
        key=lambda item: (len(item[1]), -item[0]),
    )
    feature_size = len(next(iter(values.values())))
    dense = np.zeros((len(timestamps), feature_size), dtype=np.float32)
    valid = np.zeros((len(timestamps),), dtype=bool)
    for frame_index, feature in values.items():
        dense[frame_index] = feature
        valid[frame_index] = True
    dense, valid = _interpolate_short_gaps(
        dense,
        valid,
        max_interpolation_gap,
    )

    labels: list[str] = []
    raw_labels: list[str] = []
    for timestamp in timestamps:
        label, raw_label = label_at_time(records, timestamp)
        labels.append(label)
        raw_labels.append(raw_label)
    return {
        "features": dense,
        "timestamps": np.asarray(timestamps, dtype=np.float32),
        "labels": np.asarray(labels),
        "raw_labels": np.asarray(raw_labels),
        "valid_mask": valid,
        "coverage": float(np.mean(valid)),
        "track_id": int(dominant_track),
    }


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.motion_enabled is not None:
        config["features"]["motion_enabled"] = args.motion_enabled
    if args.motion_roi_size is not None:
        if args.motion_roi_size < 8:
            raise ValueError("motion-roi-size must be at least 8")
        config["features"]["motion_roi_size"] = args.motion_roi_size
    records = read_manifest(args.manifest)
    report = validate_manifest(records)
    grouped = list(group_by_video(records).items())
    if args.max_videos is not None:
        grouped = grouped[: args.max_videos]
    if args.num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    indexed_grouped = [
        (global_index, item)
        for global_index, item in enumerate(grouped)
        if global_index % args.num_shards == args.shard_index
    ]

    backends: dict[str, object] = {}
    tracker = IoUTracker(**config["tracking"])
    extractor = PoseFeatureExtractor(**config["features"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    rejection_log = Path(args.rejection_log)
    rejection_log.parent.mkdir(parents=True, exist_ok=True)
    eval_variants = [
        item.strip()
        for item in args.eval_variants.split(",")
        if item.strip()
    ]
    invalid_variants = sorted(set(eval_variants) - set(FRAME_VARIANTS))
    if invalid_variants:
        raise ValueError(f"Unsupported eval variants: {invalid_variants}")

    saved = 0
    rejected = 0
    rejection_mode = "a" if args.resume else "w"
    with rejection_log.open(rejection_mode, encoding="utf-8") as rejected_handle:
        try:
            for shard_position, (
                video_index,
                ((dataset_name, relative_path), segments),
            ) in enumerate(indexed_grouped):
                first = segments[0]
                modality = normalize_modality(first.modality)
                if any(record.split != first.split for record in segments):
                    raise ValueError(f"Video spans multiple splits: {relative_path}")
                video_path = data_root / relative_path
                if not video_path.is_file():
                    payload = {
                        "video_path": str(video_path),
                        "reason": "missing_video",
                    }
                    rejected_handle.write(json.dumps(payload) + "\n")
                    rejected += 1
                    continue
                variants = _variants_for_video(
                    first.split,
                    f"{dataset_name}:{relative_path}",
                    args.augment_train_copies,
                    eval_variants,
                    args.seed,
                )
                for variant in variants:
                    stem = (
                        f"{video_index:05d}_{video_path.stem}_"
                        f"{variant.replace('-', '_')}"
                    )
                    destination = output_dir / f"{stem}.npz"
                    if args.resume and destination.is_file():
                        saved += 1
                        continue
                    try:
                        backend = backends.get(modality)
                        if backend is None:
                            backend = build_pose_backend(config, modality)
                            backends[modality] = backend
                        infrared_config = modality_profile(
                            config,
                            "infrared",
                            modality,
                        )
                        pose_config = modality_profile(
                            config,
                            "pose",
                            modality,
                        )
                        payload = _extract_variant(
                            backend=backend,
                            tracker=tracker,
                            extractor=extractor,
                            video_path=video_path,
                            records=segments,
                            variant=variant,
                            sample_fps=config["video"]["sample_fps"],
                            max_interpolation_gap=args.max_interpolation_gap,
                            pose_batch_size=args.pose_batch_size,
                            seed=args.seed,
                            modality=modality,
                            infrared_config={
                                **infrared_config,
                                "directory_fps": config["video"].get(
                                    "directory_fps", 25.0
                                ),
                            },
                        )
                    except RuntimeError as exc:
                        rejected_handle.write(
                            json.dumps(
                                {
                                    "video_path": str(video_path),
                                    "variant": variant,
                                    "reason": str(exc),
                                }
                            )
                            + "\n"
                        )
                        rejected += 1
                        continue
                    if float(payload["coverage"]) < args.minimum_coverage:
                        rejected_handle.write(
                            json.dumps(
                                {
                                    "video_path": str(video_path),
                                    "variant": variant,
                                    "reason": "low_pose_coverage",
                                    "coverage": payload["coverage"],
                                }
                            )
                            + "\n"
                        )
                        rejected += 1
                        continue

                    np.savez_compressed(
                        destination,
                        **payload,
                        split=np.asarray(first.split),
                        dataset=np.asarray(dataset_name),
                        video_path=np.asarray(relative_path),
                        subject_id=np.asarray(first.subject_id),
                        camera_id=np.asarray(first.camera_id),
                        modality=np.asarray(modality),
                        variant=np.asarray(variant),
                        infrared_strategy=np.asarray(
                            infrared_config["strategy"]
                        ),
                        pose_confidence=np.asarray(
                            pose_config["confidence"],
                            dtype=np.float32,
                        ),
                        pose_image_size=np.asarray(
                            pose_config["image_size"],
                            dtype=np.int64,
                        ),
                    )
                    saved += 1
                print(
                    f"[shard {args.shard_index + 1}/{args.num_shards} "
                    f"{shard_position + 1}/{len(indexed_grouped)}; "
                    f"global {video_index + 1}/{len(grouped)}] "
                    f"{video_path.name}: variants={len(variants)} saved={saved}",
                    flush=True,
                )
        finally:
            for backend in backends.values():
                backend.close()

    print(f"Manifest report: {report}")
    print(f"Saved {saved} pose caches to {output_dir.resolve()}")
    print(f"Rejected {rejected}; log: {rejection_log.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
