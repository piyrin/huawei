from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import LABELS

from tools.build_sequences import _true_intervals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit pose caches for ambiguous event timing and path/annotation "
            "conflicts without modifying source labels."
        )
    )
    parser.add_argument("--input-dir", action="append", required=True)
    parser.add_argument(
        "--output",
        default="outputs/sequence_label_audit.json",
    )
    parser.add_argument("--window-size", type=int, default=32)
    return parser


def _path_hint(path: str) -> str:
    lowered = path.lower().replace("\\", "/")
    for label in ("fall", "fallen", "lie_down", "lying", "bend", "sit_down"):
        if f"/{label}/" in lowered:
            return label
    return ""


def main() -> int:
    args = build_parser().parse_args()
    if args.window_size < 2:
        raise ValueError("window-size must be at least 2")
    findings: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    files = sorted(
        {
            path.resolve()
            for value in args.input_dir
            for path in Path(value).glob("*.npz")
        }
    )
    for path in files:
        with np.load(path, allow_pickle=False) as payload:
            if "features" not in payload:
                continue
            labels = (
                payload["labels"].astype(str)
                if "labels" in payload
                else np.repeat(
                    str(payload["label"].item()),
                    len(payload["features"]),
                )
            )
            timestamps = (
                payload["timestamps"].astype(np.float32)
                if "timestamps" in payload
                else np.arange(len(labels), dtype=np.float32)
            )
            video_path = (
                str(payload["video_path"].item())
                if "video_path" in payload
                else path.name
            )
        unknown = sorted(set(labels.tolist()) - set(LABELS))
        if unknown:
            findings.append(
                {
                    "type": "unknown_canonical_label",
                    "cache": str(path),
                    "video_path": video_path,
                    "labels": unknown,
                }
            )
            counts["unknown_canonical_label"] += 1
        events = _true_intervals(timestamps, labels, "fall")
        if events and events[0][0] <= float(
            timestamps[min(len(timestamps) - 1, args.window_size - 1)]
        ):
            findings.append(
                {
                    "type": "event_before_first_complete_window",
                    "cache": str(path),
                    "video_path": video_path,
                    "event": list(events[0]),
                }
            )
            counts["event_before_first_complete_window"] += 1
        hint = _path_hint(video_path)
        canonical = set(labels.tolist())
        conflict = (
            hint in {"lie_down", "lying"} and canonical == {"fall"}
        ) or (
            hint == "fallen" and "fall" not in canonical
        )
        if conflict:
            findings.append(
                {
                    "type": "path_annotation_conflict",
                    "cache": str(path),
                    "video_path": video_path,
                    "path_hint": hint,
                    "label_counts": dict(Counter(labels.tolist())),
                }
            )
            counts["path_annotation_conflict"] += 1
    report = {
        "schema_version": 1,
        "files_scanned": len(files),
        "finding_counts": dict(sorted(counts.items())),
        "findings": findings,
        "labels_modified": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["finding_counts"], ensure_ascii=False, indent=2))
    print(f"Audit written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
