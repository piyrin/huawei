from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize accepted pose caches and quality rejections."
    )
    parser.add_argument("--input-dir", action="append", required=True)
    parser.add_argument("--rejection-glob", action="append", default=[])
    parser.add_argument(
        "--output",
        default="outputs/formal/pose_cache_summary.json",
    )
    return parser


def _scalar(payload, name: str, default: str = "") -> str:
    if name not in payload:
        return default
    return str(payload[name].item())


def main() -> int:
    args = build_parser().parse_args()
    files = sorted(
        {
            path.resolve()
            for value in args.input_dir
            for path in Path(value).glob("*.npz")
        }
    )
    by_split: Counter[str] = Counter()
    by_variant: Counter[str] = Counter()
    by_dataset: Counter[str] = Counter()
    by_modality: Counter[str] = Counter()
    coverage_by_modality: dict[str, list[float]] = {}
    source_videos: set[str] = set()
    coverages: list[float] = []
    frames = 0
    for path in files:
        with np.load(path, allow_pickle=False) as payload:
            split = _scalar(payload, "split", "unknown")
            variant = _scalar(payload, "variant", "unknown")
            dataset = _scalar(payload, "dataset", "unknown")
            modality = _scalar(payload, "modality", "unknown").lower()
            video_path = _scalar(payload, "video_path", path.name)
            by_split[split] += 1
            by_variant[variant] += 1
            by_dataset[dataset] += 1
            by_modality[modality] += 1
            source_videos.add(f"{dataset}:{video_path}")
            coverage_value = float(payload["coverage"])
            coverages.append(coverage_value)
            coverage_by_modality.setdefault(modality, []).append(
                coverage_value
            )
            frames += int(len(payload["features"]))

    rejection_paths = sorted(
        {
            Path(path).resolve()
            for pattern in args.rejection_glob
            for path in glob.glob(pattern)
        }
    )
    rejection_reasons: Counter[str] = Counter()
    rejected_variants: set[str] = set()
    rejected_videos: set[str] = set()
    rejection_lines = 0
    for path in rejection_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                reason = str(item.get("reason", "unknown"))
                video = str(item.get("video_path", "unknown"))
                variant = str(item.get("variant", "unknown"))
                rejection_reasons[reason] += 1
                rejected_variants.add(f"{video}:{variant}")
                rejected_videos.add(video)
                rejection_lines += 1

    coverage = np.asarray(coverages, dtype=float)
    report = {
        "cache_files": len(files),
        "source_videos_accepted": len(source_videos),
        "sampled_frames": frames,
        "by_split": dict(sorted(by_split.items())),
        "by_variant": dict(sorted(by_variant.items())),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_modality": dict(sorted(by_modality.items())),
        "coverage": {
            "mean": float(np.mean(coverage)) if len(coverage) else None,
            "p05": float(np.percentile(coverage, 5)) if len(coverage) else None,
            "minimum": float(np.min(coverage)) if len(coverage) else None,
        },
        "coverage_by_modality": {
            modality: {
                "videos": len(values),
                "mean": float(np.mean(values)),
                "p05": float(np.percentile(values, 5)),
                "minimum": float(np.min(values)),
            }
            for modality, values in sorted(coverage_by_modality.items())
        },
        "rejections": {
            "log_files": [str(path) for path in rejection_paths],
            "lines": rejection_lines,
            "unique_video_variants": len(rejected_variants),
            "unique_videos": len(rejected_videos),
            "reasons": dict(sorted(rejection_reasons.items())),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
