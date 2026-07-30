from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import (
    ManifestRecord,
    read_manifest,
    validate_manifest,
    write_manifest,
)


ACTOR_PATTERN = re.compile(r"_(ch|el|mi|te|to|yo)_", re.I)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze a subject-grouped train/validation/holdout protocol from "
            "development rows only. Existing test rows are never imported."
        )
    )
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--development-output", required=True)
    parser.add_argument("--holdout-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=1.0 / 6.0)
    parser.add_argument("--holdout-ratio", type=float, default=1.0 / 6.0)
    return parser


def _group(record: ManifestRecord) -> str:
    subject = record.subject_id.strip()
    if subject and subject not in {"-1", "unknown"}:
        return f"{record.dataset}:subject:{subject}"
    match = ACTOR_PATTERN.search(record.video_path)
    if match:
        return f"{record.dataset}:actor:{match.group(1).lower()}"
    return f"{record.dataset}:video:{Path(record.video_path).stem.lower()}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.validation_ratio <= 0.0
        or args.holdout_ratio <= 0.0
        or args.validation_ratio + args.holdout_ratio >= 1.0
    ):
        raise ValueError("Invalid validation/holdout ratios")
    records = [
        record
        for value in args.input
        for record in read_manifest(value)
        if record.split in {"train", "val"}
    ]
    groups = sorted(
        {_group(record) for record in records},
        key=lambda value: hashlib.sha256(
            f"{args.seed}:{value}".encode("utf-8")
        ).hexdigest(),
    )
    if len(groups) < 3:
        raise RuntimeError("At least three subject/video groups are required")
    holdout_count = max(1, round(len(groups) * args.holdout_ratio))
    validation_count = max(1, round(len(groups) * args.validation_ratio))
    if holdout_count + validation_count >= len(groups):
        raise RuntimeError("Not enough groups remain for training")
    holdout_groups = set(groups[:holdout_count])
    validation_groups = set(
        groups[holdout_count : holdout_count + validation_count]
    )

    development: list[ManifestRecord] = []
    holdout: list[ManifestRecord] = []
    group_assignments: dict[str, str] = {}
    for record in records:
        group = _group(record)
        inferred_subject = group.rsplit(":", 1)[-1]
        if group in holdout_groups:
            split = "test"
        elif group in validation_groups:
            split = "val"
        else:
            split = "train"
        group_assignments[group] = split
        updated = replace(
            record,
            subject_id=(
                record.subject_id
                if record.subject_id.strip()
                and record.subject_id not in {"-1", "unknown"}
                else inferred_subject
            ),
            split=split,
        )
        if split == "test":
            holdout.append(updated)
        else:
            development.append(updated)
    validate_manifest(
        development + holdout,
        enforce_subject_disjoint=True,
    )
    development_path = Path(args.development_output)
    holdout_path = Path(args.holdout_output)
    write_manifest(development_path, development)
    write_manifest(holdout_path, holdout)
    report = {
        "schema_version": 1,
        "seed": args.seed,
        "source_test_rows_imported": False,
        "groups": dict(sorted(group_assignments.items())),
        "development_rows": len(development),
        "holdout_rows": len(holdout),
        "development_manifest": str(development_path.resolve()),
        "development_sha256": _sha256(development_path),
        "holdout_manifest": str(holdout_path.resolve()),
        "holdout_sha256": _sha256(holdout_path),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
