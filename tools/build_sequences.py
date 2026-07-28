from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build fixed-length TCN samples from pose feature caches."
    )
    parser.add_argument("--input-dir", default="data/features")
    parser.add_argument("--output", default="data/features/sequences.npz")
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.window_size < 2 or args.stride < 1:
        raise ValueError("window-size must be >= 2 and stride must be >= 1")

    input_dir = Path(args.input_dir)
    samples: list[np.ndarray] = []
    labels: list[str] = []
    splits: list[str] = []
    sources: list[str] = []

    for path in sorted(input_dir.glob("*.npz")):
        if path.name == Path(args.output).name:
            continue
        with np.load(path, allow_pickle=False) as payload:
            if "features" not in payload:
                continue
            features = payload["features"].astype(np.float32)
            label = str(payload["label"].item())
            split = str(payload["split"].item())
        if len(features) < args.window_size:
            continue
        for start in range(
            0,
            len(features) - args.window_size + 1,
            args.stride,
        ):
            samples.append(features[start : start + args.window_size])
            labels.append(label)
            splits.append(split)
            sources.append(path.name)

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
    )
    print(f"Wrote {len(samples)} sequences to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
