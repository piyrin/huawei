from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.augmentation import augment_pose_window
from fall_detector.dataset import (
    LABELS,
    iter_window_bounds,
    normalize_modality,
    normalize_split,
    read_manifest,
)


SEQUENCE_SCHEMA_VERSION = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leakage-safe fixed-length TCN samples."
    )
    parser.add_argument(
        "--input-dir",
        action="append",
        help=(
            "Pose-cache directory. Repeat the option to merge datasets; "
            "defaults to data/features."
        ),
    )
    parser.add_argument(
        "--split-manifest",
        action="append",
        help=(
            "Optional frozen manifest whose video-level split overrides the "
            "cached split without re-running pose extraction."
        ),
    )
    parser.add_argument(
        "--require-split-manifest-match",
        action="store_true",
        help="Skip caches absent from the supplied frozen split manifests.",
    )
    parser.add_argument("--output", default="data/features/sequences.npz")
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--minimum-frames", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--minimum-coverage", type=float, default=0.70)
    parser.add_argument(
        "--include-split",
        action="append",
        choices=("train", "val", "test"),
        help=(
            "Only include the declared split. Repeat for multiple splits; "
            "use train+val during candidate selection to keep tests physically "
            "out of the optimization artifact."
        ),
    )
    parser.add_argument("--augment-train-copies", type=int, default=1)
    parser.add_argument(
        "--augmentation-profile",
        choices=("legacy", "robust"),
        default="legacy",
        help=(
            "Pose-feature augmentation policy. 'robust' adds structured "
            "occlusion, confidence attenuation, short missing runs, time "
            "warping and track drift to training copies only."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--summary",
        default="outputs/dataset_summary.json",
    )
    return parser


def _true_intervals(
    timestamps: np.ndarray,
    labels: np.ndarray,
    target: str,
) -> list[tuple[float, float]]:
    """Return contiguous annotated intervals for one canonical label."""

    if len(timestamps) != len(labels):
        raise ValueError("timestamps and labels must have equal length")
    flags = np.asarray(labels, dtype=str) == str(target)
    intervals: list[tuple[float, float]] = []
    started: int | None = None
    for index, flag in enumerate(flags):
        if flag and started is None:
            started = index
        if started is not None and (not flag or index == len(flags) - 1):
            stopped = index if flag and index == len(flags) - 1 else index - 1
            intervals.append(
                (
                    float(timestamps[started]),
                    float(timestamps[stopped]),
                )
            )
            started = None
    return intervals


def _source_duration(timestamps: np.ndarray) -> float:
    if not len(timestamps):
        return 0.0
    if len(timestamps) == 1:
        return 0.0
    differences = np.diff(np.asarray(timestamps, dtype=np.float64))
    positive = differences[differences > 0.0]
    frame_period = float(np.median(positive)) if len(positive) else 0.0
    return max(
        0.0,
        float(timestamps[-1]) - float(timestamps[0]) + frame_period,
    )


def protocol_targets(
    frame_labels: np.ndarray,
    start: int,
    stop: int,
) -> tuple[bool, bool]:
    """Build causal event and post-fall landing targets for one window."""

    window_labels = np.asarray(frame_labels[start:stop], dtype=str)
    event_target = bool(np.any(window_labels == "fall"))
    endpoint = str(window_labels[-1]) if len(window_labels) else "unknown"
    landing_target = bool(
        endpoint in {"lie", "fallen"}
        and np.any(window_labels == "fall")
    )
    return event_target, landing_target


def causal_window_bounds(
    length: int,
    window_size: int,
    stride: int,
    minimum_frames: int,
) -> list[tuple[int, int]]:
    warmup = [
        (0, stop)
        for stop in range(minimum_frames, min(length, window_size), stride)
    ]
    return warmup + list(iter_window_bounds(length, window_size, stride))


def _scalar(payload, name: str, default: str) -> str:
    if name not in payload:
        return default
    return str(payload[name].item())


def _frame_labels(payload, frame_count: int) -> np.ndarray:
    if "labels" in payload:
        labels = payload["labels"].astype(str)
        if len(labels) != frame_count:
            raise ValueError("Frame labels length does not match features")
        return labels
    if "label" in payload:
        return np.repeat(str(payload["label"].item()), frame_count)
    raise ValueError("Pose cache is missing labels")


def main() -> int:
    args = build_parser().parse_args()
    if args.window_size < 2 or args.stride < 1:
        raise ValueError("window-size must be >= 2 and stride must be >= 1")
    if not 2 <= args.minimum_frames <= args.window_size:
        raise ValueError(
            "minimum-frames must be between 2 and window-size"
        )
    if not 0.0 < args.minimum_coverage <= 1.0:
        raise ValueError("minimum-coverage must be in (0, 1]")

    samples: list[np.ndarray] = []
    labels: list[str] = []
    splits: list[str] = []
    sources: list[str] = []
    base_sources: list[str] = []
    datasets: list[str] = []
    modalities: list[str] = []
    variants: list[str] = []
    subjects: list[str] = []
    cameras: list[str] = []
    start_times: list[float] = []
    end_times: list[float] = []
    augmented_flags: list[bool] = []
    feature_augmented_flags: list[bool] = []
    event_targets: list[bool] = []
    landing_targets: list[bool] = []
    window_pose_coverages: list[float] = []
    sample_source_indices: list[int] = []
    source_ids: list[str] = []
    source_splits_metadata: list[str] = []
    source_variants_metadata: list[str] = []
    source_durations: list[float] = []
    source_pose_coverages: list[float] = []
    event_sources: list[str] = []
    event_start_times: list[float] = []
    event_end_times: list[float] = []
    event_observable: list[bool] = []
    rng = np.random.default_rng(args.seed)
    source_splits: dict[str, set[str]] = defaultdict(set)
    source_index_by_id: dict[str, int] = {}
    split_overrides = {
        str(Path(record.video_path).resolve()).lower(): record.split
        for value in (args.split_manifest or [])
        for record in read_manifest(value)
    }

    input_dirs = [Path(value) for value in (args.input_dir or ["data/features"])]
    input_paths = sorted(
        {
            path.resolve()
            for input_dir in input_dirs
            for path in input_dir.glob("*.npz")
        }
    )
    for path in input_paths:
        if path.name == Path(args.output).name:
            continue
        with np.load(path, allow_pickle=False) as payload:
            if "features" not in payload:
                continue
            features = payload["features"].astype(np.float32)
            if features.ndim != 2:
                raise ValueError(f"Expected [time, features] in {path}")
            frame_labels = _frame_labels(payload, len(features))
            timestamps = (
                payload["timestamps"].astype(np.float32)
                if "timestamps" in payload
                else np.arange(len(features), dtype=np.float32)
            )
            valid = (
                payload["valid_mask"].astype(bool)
                if "valid_mask" in payload
                else np.ones((len(features),), dtype=bool)
            )
            video_path = _scalar(payload, "video_path", path.name)
            resolved_video = str(Path(video_path).resolve()).lower()
            if (
                args.require_split_manifest_match
                and resolved_video not in split_overrides
            ):
                continue
            split = normalize_split(
                split_overrides.get(
                    resolved_video,
                    _scalar(payload, "split", "train"),
                )
            )
            if args.include_split and split not in set(args.include_split):
                continue
            dataset = _scalar(payload, "dataset", "unknown")
            modality = normalize_modality(
                _scalar(payload, "modality", "rgb")
            )
            variant = _scalar(payload, "variant", "original")
            subject = _scalar(payload, "subject_id", "")
            camera = _scalar(payload, "camera_id", "")

        base_source = f"{dataset}:{video_path}"
        source = f"{base_source}:{variant}"
        source_splits[base_source].add(split)
        if len(features) < args.window_size:
            continue
        source_index = source_index_by_id.get(source)
        if source_index is None:
            source_index = len(source_ids)
            source_index_by_id[source] = source_index
            source_ids.append(source)
            source_splits_metadata.append(split)
            source_variants_metadata.append(variant)
            source_durations.append(_source_duration(timestamps))
            source_pose_coverages.append(float(np.mean(valid)))
            for event_start, event_end in _true_intervals(
                timestamps,
                frame_labels,
                "fall",
            ):
                event_sources.append(source)
                event_start_times.append(event_start)
                event_end_times.append(event_end)
                interval_selector = (
                    (timestamps >= event_start)
                    & (timestamps <= event_end)
                )
                event_observable.append(
                    bool(np.any(valid[interval_selector]))
                )
        for start, stop in causal_window_bounds(
            len(features),
            args.window_size,
            args.stride,
            args.minimum_frames,
        ):
            coverage = float(np.mean(valid[start:stop]))
            label = str(frame_labels[stop - 1]).lower()
            if coverage < args.minimum_coverage or label not in LABELS:
                continue
            window = features[start:stop]
            if len(window) < args.window_size:
                padding = np.repeat(
                    window[:1],
                    args.window_size - len(window),
                    axis=0,
                )
                window = np.concatenate([padding, window], axis=0)
            event_target, landing_target = protocol_targets(
                frame_labels,
                start,
                stop,
            )

            def append_sample(
                values: np.ndarray,
                is_augmented: bool,
                feature_augmented: bool,
            ) -> None:
                samples.append(values.astype(np.float32, copy=False))
                labels.append(label)
                splits.append(split)
                sources.append(source)
                base_sources.append(base_source)
                datasets.append(dataset)
                modalities.append(modality)
                variants.append(variant)
                subjects.append(subject)
                cameras.append(camera)
                start_times.append(float(timestamps[start]))
                end_times.append(float(timestamps[stop - 1]))
                augmented_flags.append(is_augmented)
                feature_augmented_flags.append(feature_augmented)
                event_targets.append(event_target)
                landing_targets.append(landing_target)
                window_pose_coverages.append(coverage)
                sample_source_indices.append(source_index)

            append_sample(window, variant != "original", False)
            if split == "train":
                for _ in range(args.augment_train_copies):
                    append_sample(
                        augment_pose_window(
                            window,
                            rng,
                            profile=args.augmentation_profile,
                        ),
                        True,
                        True,
                    )

    leaking_sources = sorted(
        source for source, values in source_splits.items() if len(values) > 1
    )
    if leaking_sources:
        raise RuntimeError(
            "Source video leakage across splits: "
            + ", ".join(leaking_sources[:5])
        )
    if not samples:
        raise RuntimeError("No sequences were created; check feature files")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema_version=np.asarray(SEQUENCE_SCHEMA_VERSION, dtype=np.int64),
        features=np.stack(samples).astype(np.float32),
        labels=np.asarray(labels),
        event_targets=np.asarray(event_targets, dtype=bool),
        landing_targets=np.asarray(landing_targets, dtype=bool),
        window_pose_coverage=np.asarray(
            window_pose_coverages,
            dtype=np.float32,
        ),
        splits=np.asarray(splits),
        sources=np.asarray(sources),
        source_indices=np.asarray(sample_source_indices, dtype=np.int64),
        base_sources=np.asarray(base_sources),
        datasets=np.asarray(datasets),
        modalities=np.asarray(modalities),
        variants=np.asarray(variants),
        subjects=np.asarray(subjects),
        cameras=np.asarray(cameras),
        start_times=np.asarray(start_times, dtype=np.float32),
        end_times=np.asarray(end_times, dtype=np.float32),
        is_augmented=np.asarray(augmented_flags, dtype=bool),
        feature_augmented=np.asarray(feature_augmented_flags, dtype=bool),
        source_ids=np.asarray(source_ids),
        source_splits=np.asarray(source_splits_metadata),
        source_variants=np.asarray(source_variants_metadata),
        source_durations=np.asarray(source_durations, dtype=np.float32),
        source_pose_coverage=np.asarray(
            source_pose_coverages,
            dtype=np.float32,
        ),
        event_sources=np.asarray(event_sources),
        event_start_times=np.asarray(event_start_times, dtype=np.float32),
        event_end_times=np.asarray(event_end_times, dtype=np.float32),
        event_observable=np.asarray(event_observable, dtype=bool),
    )

    split_counts = Counter(splits)
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for split, label in zip(splits, labels, strict=True):
        label_counts[split][label] += 1
    summary = {
        "samples": len(samples),
        "sources": len(set(base_sources)),
        "feature_shape": list(samples[0].shape),
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "split_counts": dict(sorted(split_counts.items())),
        "label_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(label_counts.items())
        },
        "augmented_samples": int(sum(augmented_flags)),
        "event_positive_samples": int(sum(event_targets)),
        "landing_positive_samples": int(sum(landing_targets)),
        "annotated_events": len(event_sources),
        "observable_events": int(sum(event_observable)),
        "evaluated_hours": float(sum(source_durations) / 3600.0),
        "mean_source_pose_coverage": float(
            np.mean(source_pose_coverages)
        ),
        "sources_pose_coverage_ge_0_80": float(
            np.mean(np.asarray(source_pose_coverages) >= 0.80)
        ),
        "window_size": args.window_size,
        "minimum_frames": args.minimum_frames,
        "stride": args.stride,
        "minimum_coverage": args.minimum_coverage,
        "augmentation_profile": args.augmentation_profile,
        "included_splits": (
            sorted(set(args.include_split))
            if args.include_split
            else ["train", "val", "test"]
        ),
        "seed": args.seed,
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote sequences to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
