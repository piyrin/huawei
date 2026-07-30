from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


LABELS = ("normal", "sit", "bend", "lie", "fall", "fallen")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create deterministic pose caches for pipeline smoke tests."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/smoke/features",
    )
    parser.add_argument("--seed", type=int, default=123)
    return parser


def _prototype(label: str, length: int) -> np.ndarray:
    values = np.zeros((length, 60), dtype=np.float32)
    values[:, :51:3] = 0.5
    values[:, 1:51:3] = np.linspace(0.2, 0.8, 17)
    values[:, 2:51:3] = 0.95
    values[:, 57] = 0.95
    if label == "normal":
        values[:, 51] = 0.45
        values[:, 52] = 0.45
    elif label == "sit":
        values[:, 51] = 0.85
        values[:, 52] = 0.62
        values[:, 55] = 0.25
    elif label == "bend":
        values[:, 51] = 0.90
        values[:, 52] = 0.58
        values[:, 55] = 0.50
    elif label == "lie":
        values[:, 51] = 1.50
        values[:, 52] = 0.72
        values[:, 55] = 0.88
        values[:, 58:] = 1.0
    elif label == "fall":
        ramp = np.linspace(0.0, 1.0, length)
        values[:, 51] = 0.45 + 1.10 * ramp
        values[:, 52] = 0.40 + 0.35 * ramp
        values[:, 53] = np.gradient(values[:, 52]) * 12
        values[:, 54] = np.maximum(values[:, 53], 0)
        values[:, 55] = ramp
        values[:, 56] = np.gradient(ramp) * 4
        values[:, 58] = ramp > 0.75
        values[:, 59] = ramp > 0.60
    elif label == "fallen":
        values[:, 51] = 1.55
        values[:, 52] = 0.76
        values[:, 55] = 0.95
        values[:, 58:] = 1.0
    return values


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    length = 64
    timestamps = np.arange(length, dtype=np.float32) / 12.0
    count = 0
    for split in ("train", "val", "test"):
        for label in LABELS:
            for replicate in range(2 if split == "train" else 1):
                features = _prototype(label, length)
                features += rng.normal(0.0, 0.005, features.shape).astype(
                    np.float32
                )
                name = f"{split}_{label}_{replicate}.npz"
                np.savez_compressed(
                    output_dir / name,
                    features=features,
                    timestamps=timestamps,
                    labels=np.repeat(label, length),
                    raw_labels=np.repeat(label, length),
                    valid_mask=np.ones((length,), dtype=bool),
                    coverage=np.asarray(1.0),
                    track_id=np.asarray(1),
                    split=np.asarray(split),
                    dataset=np.asarray("smoke"),
                    video_path=np.asarray(name.replace(".npz", ".mp4")),
                    subject_id=np.asarray(f"{split}_{label}_{replicate}"),
                    camera_id=np.asarray("1"),
                    modality=np.asarray("rgb"),
                    variant=np.asarray("original"),
                )
                count += 1
    print(f"Wrote {count} smoke pose caches to {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
