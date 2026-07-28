from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import (
    ManifestRecord,
    validate_manifest,
    write_manifest,
)


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
NORMAL_HINTS = {
    "no_fall",
    "nofall",
    "non_fall",
    "nonfall",
    "not_fall",
    "notfall",
    "normal",
    "adl",
}
FALL_HINTS = {"fall", "falls", "fallen"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create the canonical external-test manifest for the Kaggle "
            "Fall Video Dataset."
        )
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument(
        "--output",
        default="data/manifests/kaggle_fall_video.csv",
    )
    parser.add_argument(
        "--metadata",
        help=(
            "Optional CSV containing a video/file/path column and a label/action "
            "column. Directory-name inference is used when omitted."
        ),
    )
    return parser


def _normalize_tokens(path: Path) -> set[str]:
    text = str(path).lower().replace("-", "_").replace(" ", "_")
    tokens = set(text.replace("\\", "/").replace(".", "/").split("/"))
    tokens.update(part for token in list(tokens) for part in token.split("_"))
    return tokens


def _canonical_label(raw_label: str) -> str:
    value = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if value in NORMAL_HINTS or value in {"0", "false", "negative"}:
        return "normal"
    if value in FALL_HINTS or value in {"1", "true", "positive"}:
        return "fall"
    if "no_fall" in value or "non_fall" in value or "not_fall" in value:
        return "normal"
    if "fall" in value:
        return "fall"
    raise ValueError(f"Cannot map Kaggle label: {raw_label!r}")


def _infer_label(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root)
    normalized = str(relative).lower().replace("-", "_").replace(" ", "_")
    if any(hint in normalized for hint in NORMAL_HINTS):
        return "No_Fall", "normal"
    tokens = _normalize_tokens(relative)
    if tokens & FALL_HINTS or "fall" in path.stem.lower():
        return "Fall", "fall"
    raise ValueError(
        f"Cannot infer Fall/No_Fall from path: {relative}. "
        "Provide --metadata with explicit labels."
    )


def _metadata_rows(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    lookup: dict[str, str] = {}
    for row in rows:
        video = next(
            (
                row[key]
                for key in ("video", "video_path", "file", "filename", "path")
                if row.get(key)
            ),
            None,
        )
        raw_label = next(
            (
                row[key]
                for key in ("label", "action", "class", "target")
                if row.get(key) is not None and str(row[key]).strip()
            ),
            None,
        )
        if video and raw_label is not None:
            lookup[Path(str(video)).name.lower()] = str(raw_label)
    if not lookup:
        raise ValueError("Metadata CSV did not contain usable video and label columns")
    return lookup


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    metadata = _metadata_rows(Path(args.metadata)) if args.metadata else {}
    videos = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise RuntimeError(f"No videos found below {root}")

    records: list[ManifestRecord] = []
    unresolved: list[str] = []
    for video in videos:
        metadata_label = metadata.get(video.name.lower())
        try:
            if metadata_label is None:
                raw_label, label = _infer_label(video, root)
            else:
                raw_label = metadata_label
                label = _canonical_label(metadata_label)
        except ValueError:
            unresolved.append(str(video.relative_to(root)))
            continue
        digest = hashlib.sha1(
            str(video.relative_to(root)).encode("utf-8")
        ).hexdigest()[:12]
        records.append(
            ManifestRecord(
                dataset="kaggle:payutch/fall-video-dataset",
                video_path=str(video),
                subject_id=f"external_{digest}",
                camera_id="unknown",
                modality="rgb",
                start_time=None,
                end_time=None,
                raw_label=raw_label,
                label=label,
                split="test",
            )
        )
    if unresolved:
        preview = ", ".join(unresolved[:5])
        raise RuntimeError(
            f"Could not infer labels for {len(unresolved)} videos: {preview}"
        )
    report = validate_manifest(records, enforce_subject_disjoint=True)
    output = Path(args.output)
    write_manifest(output, records)
    print(f"Wrote {len(records)} external-test videos to {output.resolve()}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
