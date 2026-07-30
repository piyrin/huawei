from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create an external-test manifest for the Thermal Mannequin "
            "Fall Image Dataset (real thermal camera, outdoor harbor scenes)."
        )
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Root of the downloaded thermal mannequin dataset",
    )
    parser.add_argument(
        "--output",
        default="data/manifests/thermal_mannequin.csv",
    )
    return parser


def _video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps <= 0:
        raise RuntimeError(f"Invalid FPS ({fps}) for video: {path}")
    return frame_count / fps


def _resolve_video_dir(input_dir: Path) -> Path:
    """Find the videos/ directory inside whatever kagglehub returns."""
    video_dir = input_dir / "videos"
    if video_dir.is_dir():
        return video_dir
    # Kagglehub may nest the dataset under a versioned subdirectory.
    for candidate in sorted(input_dir.glob("**/videos")):
        if candidate.is_dir():
            return candidate
    # Fall back to the root itself if it contains videos directly.
    return input_dir


def _label_from_filename(name: str) -> tuple[str, str]:
    """All thermal mannequin videos depict falls; use filename for raw label."""
    stem = Path(name).stem.lower()
    # Some filenames include activity hints — preserve them as raw labels.
    if any(word in stem for word in ("throw", "push", "drop", "walk")):
        return stem, "fall"
    return "mannequin_fall", "fall"


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.input_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    video_dir = _resolve_video_dir(root)
    videos = sorted(
        path
        for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise RuntimeError(
            f"No thermal videos found below {root}. "
            "Run `python tools/download_datasets.py thermal-mannequin` first."
        )

    records: list[ManifestRecord] = []
    skipped: list[str] = []
    for video in videos:
        try:
            duration = _video_duration(video)
        except RuntimeError as exc:
            skipped.append(f"{video.relative_to(root)}: {exc}")
            continue

        if duration <= 0.5:
            skipped.append(f"{video.relative_to(root)}: too short ({duration:.1f}s)")
            continue

        digest = hashlib.sha1(
            str(video.relative_to(root)).encode("utf-8")
        ).hexdigest()[:12]
        raw_label, label = _label_from_filename(video.name)
        records.append(
            ManifestRecord(
                dataset="thermal:ivannikolov/thermal-mannequin-fall-image-dataset",
                video_path=str(video),
                subject_id=f"mannequin_{digest}",
                camera_id="hikvision_ds_2td2235d",
                modality="thermal",
                start_time=0.0,
                end_time=duration,
                raw_label=raw_label,
                label=label,
                split="test",
            )
        )

    if skipped:
        preview = ", ".join(skipped[:5])
        print(f"Skipped {len(skipped)} videos: {preview}", file=sys.stderr)

    if not records:
        raise RuntimeError("No usable thermal videos found after filtering")

    report = validate_manifest(records, enforce_subject_disjoint=True)
    output = Path(args.output)
    write_manifest(output, records)
    print(f"Wrote {len(records)} thermal-test videos to {output.resolve()}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
