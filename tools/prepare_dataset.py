from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import ManifestRecord, write_manifest


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create an editable video manifest from a directory tree."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", default="data/manifests/all.csv")
    parser.add_argument("--split", default="train")
    parser.add_argument("--modality", default="rgb")
    parser.add_argument("--dataset", default="local")
    parser.add_argument(
        "--default-label",
        help="Canonical label when parent folder is not one of the six classes",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    videos = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    records: list[ManifestRecord] = []
    for video in videos:
        relative = video.relative_to(input_dir)
        raw_label = video.parent.name
        label = args.default_label or raw_label.lower()
        records.append(
            ManifestRecord.from_row(
                {
                    "dataset": args.dataset,
                    "video_path": relative.as_posix(),
                    "subject_id": "",
                    "camera_id": "",
                    "modality": args.modality,
                    "raw_label": raw_label,
                    "label": label,
                    "split": args.split,
                }
            )
        )
    output = Path(args.output)
    write_manifest(output, records)

    print(f"Wrote {len(videos)} records to {output.resolve()}")
    print("Review subject_id, camera_id and split before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
