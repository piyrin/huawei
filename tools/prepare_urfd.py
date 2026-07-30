from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import (
    ManifestRecord,
    map_urfd_posture,
    validate_manifest,
    write_manifest,
)


SEQUENCE_PATTERN = re.compile(r"(fall|adl)-(\d{2})", re.IGNORECASE)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create the independent URFD Camera-0 RGB test manifest. "
            "Depth and accelerometer values are never read."
        )
    )
    parser.add_argument("--root", default="data/raw/urfd")
    parser.add_argument("--output", default="data/manifests/urfd_rgb_test.csv")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--rejection-log",
        default="outputs/urfd_rejections.jsonl",
    )
    return parser


def _read_postures(path: Path) -> dict[str, list[tuple[int, int]]]:
    result: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.reader(handle), start=1):
            if not row or str(row[0]).strip().startswith("#"):
                continue
            try:
                sequence = str(row[0]).strip().lower()
                frame = int(str(row[1]).strip())
                posture = int(float(str(row[2]).strip()))
            except (IndexError, ValueError):
                if row_number == 1:
                    continue
                raise ValueError(f"Invalid URFD annotation row {row_number}: {row}")
            if not SEQUENCE_PATTERN.fullmatch(sequence):
                raise ValueError(f"Unknown URFD sequence name: {sequence!r}")
            map_urfd_posture(
                posture,
                is_fall_sequence=sequence.startswith("fall-"),
            )
            result[sequence].append((frame, posture))
    return dict(result)


def _find_frame_directory(root: Path, sequence: str) -> Path:
    candidates: list[Path] = []
    for directory in root.rglob("*"):
        if not directory.is_dir():
            continue
        normalized = directory.name.lower()
        if sequence not in normalized or "cam0" not in normalized:
            continue
        if any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in directory.iterdir()
        ):
            candidates.append(directory)
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one Camera-0 RGB frame directory for {sequence}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _contiguous_segments(
    rows: list[tuple[int, int]],
    *,
    fps: float,
    is_fall_sequence: bool,
) -> list[tuple[str, int, int]]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    ordered = sorted(rows)
    if not ordered:
        return []
    segments: list[tuple[str, int, int]] = []
    start_frame = ordered[0][0]
    previous_frame = ordered[0][0]
    label = map_urfd_posture(
        ordered[0][1],
        is_fall_sequence=is_fall_sequence,
    )
    for frame, posture in ordered[1:]:
        current = map_urfd_posture(
            posture,
            is_fall_sequence=is_fall_sequence,
        )
        if current != label or frame != previous_frame + 1:
            segments.append((label, start_frame, previous_frame + 1))
            start_frame = frame
            label = current
        previous_frame = frame
    segments.append((label, start_frame, previous_frame + 1))
    return segments


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root)
    annotations: dict[str, list[tuple[int, int]]] = {}
    for name in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        current = _read_postures(path)
        overlap = set(annotations) & set(current)
        if overlap:
            raise ValueError(f"Duplicate URFD annotation sequences: {sorted(overlap)}")
        annotations.update(current)

    records: list[ManifestRecord] = []
    rejections: list[dict[str, object]] = []
    for sequence, rows in sorted(annotations.items()):
        try:
            frame_dir = _find_frame_directory(root, sequence)
        except FileNotFoundError as exc:
            rejections.append({"sequence": sequence, "reason": str(exc)})
            continue
        is_fall = sequence.startswith("fall-")
        for label, start_frame, stop_frame in _contiguous_segments(
            rows,
            fps=args.fps,
            is_fall_sequence=is_fall,
        ):
            records.append(
                ManifestRecord(
                    dataset="urfd:camera0-rgb",
                    video_path=str(frame_dir.resolve()),
                    subject_id="",
                    camera_id="camera_0",
                    modality="rgb",
                    start_time=start_frame / args.fps,
                    end_time=stop_frame / args.fps,
                    raw_label=f"posture_{label}",
                    label=label,
                    split="test",
                )
            )
    if not records:
        raise RuntimeError("No URFD RGB sequences could be prepared")
    report = validate_manifest(records)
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
                "annotation_only_from_depth_metadata": True,
                "model_inputs": ["camera_0_rgb"],
                "forbidden_inputs": ["depth", "accelerometer"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
