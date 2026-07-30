from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import (
    ManifestRecord,
    map_gmdcsa24_label,
    validate_manifest,
    write_manifest,
)


CLASS_PATTERN = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z ()_-]*?)\s*"
    r"\[\s*(?P<start>\d+(?:\.\d+)?)\s+to\s+"
    r"(?P<end>\d+(?:\.\d+)?)\s*\]",
)
SUBJECT_PATTERN = re.compile(r"subject\s*([1-4])", re.IGNORECASE)
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
SUBJECT_SPLITS = {"1": "train", "2": "train", "3": "val", "4": "test"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert GMDCSA24 v2.1 to the canonical, subject-disjoint "
            "RGB manifest."
        )
    )
    parser.add_argument("--root", default="data/raw/gmdcsa24")
    parser.add_argument(
        "--output",
        default="data/manifests/gmdcsa24_v2_1.csv",
    )
    parser.add_argument(
        "--rejection-log",
        default="outputs/gmdcsa24_rejections.jsonl",
    )
    return parser


def parse_class_segments(value: str) -> list[tuple[str, float, float]]:
    segments: list[tuple[str, float, float]] = []
    for match in CLASS_PATTERN.finditer(value):
        raw_label = match.group("label").strip(" ;:")
        start = float(match.group("start"))
        end = float(match.group("end"))
        if end <= start:
            raise ValueError(
                f"Invalid GMDCSA24 interval {raw_label}[{start} to {end}]"
            )
        segments.append((raw_label, start, end))
    if not segments:
        raise ValueError(f"No labelled interval in GMDCSA24 Classes: {value!r}")
    return segments


def _normalized_row(row: dict[str | None, str | list[str] | None]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    overflow: list[str] = []
    for key, value in row.items():
        if key is None:
            if isinstance(value, list):
                overflow.extend(str(item) for item in value)
            continue
        text = " ".join(str(item) for item in value) if isinstance(value, list) else str(value or "")
        normalized[key.strip().lower()] = text.strip()
    if overflow:
        normalized["classes"] = ",".join(
            [normalized.get("classes", ""), *overflow]
        ).strip(",")
    return normalized


def _find_video(
    subject_dir: Path,
    category: str,
    file_name: str,
) -> Path:
    direct = subject_dir / category / file_name
    if direct.is_file():
        return direct
    candidates = [
        path
        for path in (subject_dir / category).rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and path.name.casefold() == file_name.casefold()
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one video for {subject_dir.name}/{category}/{file_name}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def records_from_subject(
    subject_dir: Path,
    *,
    split: str,
) -> tuple[list[ManifestRecord], list[dict[str, object]]]:
    match = SUBJECT_PATTERN.fullmatch(subject_dir.name.strip())
    if not match:
        raise ValueError(f"Unrecognized GMDCSA24 subject directory: {subject_dir}")
    subject_id = f"subject_{match.group(1)}"
    records: list[ManifestRecord] = []
    rejections: list[dict[str, object]] = []
    for category in ("ADL", "Fall"):
        annotation = subject_dir / f"{category}.csv"
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        with annotation.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_number, source_row in enumerate(reader, start=2):
                row = _normalized_row(source_row)
                file_name = row.get("file name", "").strip()
                classes = row.get("classes", "").strip()
                if not file_name or not classes:
                    rejections.append(
                        {
                            "annotation": str(annotation.resolve()),
                            "row": row_number,
                            "reason": "missing_file_or_classes",
                            "file_name": file_name,
                            "classes": classes,
                        }
                    )
                    continue
                try:
                    video = _find_video(subject_dir, category, file_name)
                    segments = parse_class_segments(classes)
                except (FileNotFoundError, ValueError) as exc:
                    rejections.append(
                        {
                            "annotation": str(annotation.resolve()),
                            "row": row_number,
                            "reason": str(exc),
                            "file_name": file_name,
                            "classes": classes,
                        }
                    )
                    continue
                for raw_label, start, end in segments:
                    try:
                        label = map_gmdcsa24_label(raw_label)
                    except ValueError as exc:
                        rejections.append(
                            {
                                "annotation": str(annotation.resolve()),
                                "row": row_number,
                                "reason": str(exc),
                                "file_name": file_name,
                                "raw_label": raw_label,
                            }
                        )
                        continue
                    records.append(
                        ManifestRecord(
                            dataset="gmdcsa24:v2.1",
                            video_path=str(video.resolve()),
                            subject_id=subject_id,
                            camera_id="camera_0",
                            modality="rgb",
                            start_time=start,
                            end_time=end,
                            raw_label=raw_label,
                            label=label,
                            split=split,
                        )
                    )
    return records, rejections


def discover_subjects(root: Path) -> Iterable[tuple[Path, str]]:
    for directory in sorted(path for path in root.rglob("*") if path.is_dir()):
        match = SUBJECT_PATTERN.fullmatch(directory.name.strip())
        if match and (directory / "ADL.csv").is_file():
            yield directory, SUBJECT_SPLITS[match.group(1)]


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root)
    subjects = list(discover_subjects(root))
    if len(subjects) != 4:
        raise RuntimeError(
            f"Expected four GMDCSA24 subject directories, found {len(subjects)}"
        )
    records: list[ManifestRecord] = []
    rejections: list[dict[str, object]] = []
    for subject_dir, split in subjects:
        subject_records, subject_rejections = records_from_subject(
            subject_dir,
            split=split,
        )
        records.extend(subject_records)
        rejections.extend(subject_rejections)
    report = validate_manifest(records, enforce_subject_disjoint=True)
    output = Path(args.output)
    write_manifest(output, records)
    rejection_path = Path(args.rejection_log)
    rejection_path.parent.mkdir(parents=True, exist_ok=True)
    rejection_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False) + "\n"
            for item in rejections
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "manifest": str(output.resolve()),
                "report": report,
                "rejections": len(rejections),
                "rejection_log": str(rejection_path.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
