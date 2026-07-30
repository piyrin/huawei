from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate resumable pose-cache NPZ files."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--remove-invalid", action="store_true")
    parser.add_argument("--report")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.input_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    invalid: list[dict[str, str]] = []
    paths = sorted(root.glob("*.npz"))
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as payload:
                features = payload["features"]
                timestamps = payload["timestamps"]
                labels = payload["labels"]
                valid = payload["valid_mask"]
                if features.ndim != 2 or features.shape[1] != 60:
                    raise ValueError(f"unexpected feature shape {features.shape}")
                if not (
                    len(features) == len(timestamps) == len(labels) == len(valid)
                ):
                    raise ValueError("time-aligned arrays differ in length")
                for field in (
                    "split",
                    "dataset",
                    "video_path",
                    "variant",
                    "coverage",
                ):
                    if field not in payload:
                        raise ValueError(f"missing field {field}")
        except Exception as exc:
            invalid.append({"path": str(path), "error": repr(exc)})

    removed = 0
    if args.remove_invalid:
        for item in invalid:
            path = Path(item["path"]).resolve()
            if root not in path.parents:
                raise RuntimeError(f"Refusing to remove path outside cache: {path}")
            path.unlink()
            removed += 1
    report = {
        "input_dir": str(root),
        "files": len(paths),
        "valid": len(paths) - len(invalid),
        "invalid": invalid,
        "removed": removed,
    }
    if args.report:
        destination = Path(args.report)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not invalid or args.remove_invalid else 1


if __name__ == "__main__":
    raise SystemExit(main())
