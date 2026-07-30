from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import ManifestRecord, validate_manifest, write_manifest


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _infer_label(path: Path) -> tuple[str, str]:
    text = "/".join(part.lower() for part in path.parts)
    non_fall_tokens = ("nonfall", "non_fall", "no_fall", "adl", "normal")
    if any(token in text for token in non_fall_tokens):
        return "normal", "adl"
    if "fall" in text:
        return "fall", "fall"
    raise ValueError(
        f"Cannot infer fall/ADL label from path {path}; "
        "place it below a fall or adl/normal directory"
    )


def _stable_split(key: str, train_ratio: float, val_ratio: float) -> str:
    value = int.from_bytes(
        hashlib.sha256(key.encode("utf-8")).digest()[:8],
        "big",
    ) / float(2**64)
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def _identifier(path: Path, prefix: str) -> str:
    pattern = re.compile(rf"(?:{prefix}|{'person' if prefix == 'subject' else prefix})[_-]?(\d+)", re.I)
    match = pattern.search("/".join(path.parts))
    return f"{prefix}_{int(match.group(1)):02d}" if match else ""


def discover_sequences(root: Path) -> list[Path]:
    videos = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    image_directories = sorted(
        {
            path.parent
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        }
    )
    return videos + image_directories


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a strict thermal-video manifest from TSF-style video files "
            "or directories of image frames."
        )
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="tsf")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--external-test-only",
        action="store_true",
        help="Mark every sequence as test for independent cross-domain evaluation",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Thermal dataset root not found: {root}")
    if args.train_ratio <= 0 or args.val_ratio < 0:
        raise ValueError("Invalid split ratios")
    if args.train_ratio + args.val_ratio >= 1.0 and not args.external_test_only:
        raise ValueError("train_ratio + val_ratio must be below 1")

    records: list[ManifestRecord] = []
    for sequence in discover_sequences(root):
        relative = sequence.relative_to(root).as_posix()
        label, raw_label = _infer_label(sequence.relative_to(root))
        split = (
            "test"
            if args.external_test_only
            else _stable_split(relative, args.train_ratio, args.val_ratio)
        )
        records.append(
            ManifestRecord(
                dataset=str(args.dataset),
                video_path=relative,
                subject_id=_identifier(sequence.relative_to(root), "subject"),
                camera_id=_identifier(sequence.relative_to(root), "camera"),
                modality="thermal",
                start_time=None,
                end_time=None,
                raw_label=raw_label,
                label=label,
                split=split,
            )
        )
    if not records:
        raise RuntimeError(f"No videos or image sequences found below {root}")
    report = validate_manifest(records)
    write_manifest(args.output, records)
    print(f"Wrote {len(records)} thermal sequences to {Path(args.output).resolve()}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
