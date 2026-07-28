from __future__ import annotations

import argparse
import csv
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
FIELDS = (
    "video_path",
    "subject_id",
    "scene_id",
    "camera_id",
    "modality",
    "action",
    "start_time",
    "end_time",
    "split",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create an editable video manifest from a directory tree."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", default="data/manifests/all.csv")
    parser.add_argument("--split", default="train")
    parser.add_argument("--modality", default="rgb")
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
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for video in videos:
            relative = video.relative_to(input_dir)
            writer.writerow(
                {
                    "video_path": relative.as_posix(),
                    "subject_id": "",
                    "scene_id": "",
                    "camera_id": "",
                    "modality": args.modality,
                    "action": video.parent.name,
                    "start_time": "",
                    "end_time": "",
                    "split": args.split,
                }
            )

    print(f"Wrote {len(videos)} records to {output.resolve()}")
    print("Review subject_id, scene_id and split before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
