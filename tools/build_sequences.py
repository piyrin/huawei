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
from fall_detector.dataset import LABELS, iter_window_bounds, normalize_split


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
    parser.add_argument("--output", default="data/features/sequences.npz")
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--minimum-coverage", type=float, default=0.70)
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
    rng = np.random.default_rng(args.seed)
    source_splits: dict[str, set[str]] = defaultdict(set)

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
            split = normalize_split(_scalar(payload, "split", "train"))
            dataset = _scalar(payload, "dataset", "unknown")
            video_path = _scalar(payload, "video_path", path.name)
            modality = _scalar(payload, "modality", "rgb")
            variant = _scalar(payload, "variant", "original")
            subject = _scalar(payload, "subject_id", "")
            camera = _scalar(payload, "camera_id", "")

        base_source = f"{dataset}:{video_path}"
        source = f"{base_source}:{variant}"
        source_splits[base_source].add(split)
        if len(features) < args.window_size:
            continue
        for start, stop in iter_window_bounds(
            len(features),
            args.window_size,
            args.stride,
        ):
            coverage = float(np.mean(valid[start:stop]))
            label = str(frame_labels[stop - 1]).lower()
            if coverage < args.minimum_coverage or label not in LABELS:
                continue
            window = features[start:stop]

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
        features=np.stack(samples).astype(np.float32),
        labels=np.asarray(labels),
        splits=np.asarray(splits),
        sources=np.asarray(sources),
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
    )

    split_counts = Counter(splits)
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for split, label in zip(splits, labels, strict=True):
        label_counts[split][label] += 1
    summary = {
        "samples": len(samples),
        "sources": len(set(base_sources)),
        "feature_shape": list(samples[0].shape),
        "split_counts": dict(sorted(split_counts.items())),
        "label_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(label_counts.items())
        },
        "augmented_samples": int(sum(augmented_flags)),
        "window_size": args.window_size,
        "stride": args.stride,
        "minimum_coverage": args.minimum_coverage,
        "augmentation_profile": args.augmentation_profile,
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
