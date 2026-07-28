from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import (
    ManifestRecord,
    map_omnifall_label,
    validate_manifest,
    write_manifest,
)


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the canonical manifest from an OmniFall config."
    )
    parser.add_argument("--config", default="of-syn")
    parser.add_argument(
        "--output",
        default="data/manifests/omnifall_of_syn.csv",
    )
    parser.add_argument(
        "--video-root",
        help="Root containing source videos when the dataset has labels only",
    )
    parser.add_argument(
        "--with-video",
        action="store_true",
        help="Use the optional omnifall package to materialize video paths",
    )
    parser.add_argument("--max-videos", type=int)
    parser.add_argument(
        "--require-video",
        action="store_true",
        help="Drop rows whose video path cannot be resolved locally",
    )
    return parser


def _label_name(split: Any, value: Any) -> str:
    feature = getattr(split, "features", {}).get("label")
    if hasattr(feature, "int2str") and isinstance(value, int):
        return str(feature.int2str(value))
    return str(value)


def _resolve_video(
    row: dict[str, Any],
    video_root: Path | None,
    video_index: dict[str, list[Path]] | None = None,
) -> str | None:
    video = row.get("video")
    if isinstance(video, str) and video:
        return str(Path(video).resolve())
    if isinstance(video, dict):
        candidate = video.get("path")
        if candidate:
            return str(Path(candidate).resolve())

    raw_path = str(row["path"])
    if video_root is None:
        return raw_path
    direct = video_root / raw_path
    if direct.is_file():
        return str(direct.resolve())
    for extension in VIDEO_EXTENSIONS:
        candidate = direct.with_suffix(extension)
        if candidate.is_file():
            return str(candidate.resolve())
    normalized = Path(raw_path).with_suffix("").as_posix().lower().lstrip("./")
    matches = (video_index or {}).get(normalized, [])
    if not matches:
        matches = (video_index or {}).get(Path(raw_path).stem.lower(), [])
    if len(matches) == 1:
        return str(matches[0].resolve())
    return None


def _build_video_index(video_root: Path | None) -> dict[str, list[Path]]:
    if video_root is None:
        return {}
    index: dict[str, list[Path]] = {}
    for path in video_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        relative = path.relative_to(video_root).with_suffix("").as_posix().lower()
        for key in (relative, path.stem.lower()):
            index.setdefault(key, []).append(path)
    return index


def records_from_splits(
    splits: dict[str, Iterable[dict[str, Any]]],
    *,
    config: str,
    video_root: Path | None = None,
    max_videos: int | None = None,
    require_video: bool = False,
) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    accepted_videos: set[str] = set()
    video_index = _build_video_index(video_root)
    for split_name, split in splits.items():
        canonical_split = "val" if split_name == "validation" else split_name
        for row in split:
            video_path = _resolve_video(row, video_root, video_index)
            if video_path is None:
                if require_video:
                    continue
                video_path = str(row["path"])
            if (
                max_videos is not None
                and video_path not in accepted_videos
                and len(accepted_videos) >= max_videos
            ):
                continue
            accepted_videos.add(video_path)
            raw_label = _label_name(split, row["label"])
            records.append(
                ManifestRecord(
                    dataset=f"omnifall:{config}:{row.get('dataset', 'unknown')}",
                    video_path=video_path,
                    subject_id=str(row.get("subject", "")),
                    camera_id=str(row.get("cam", "")),
                    modality="synthetic_rgb" if "syn" in config else "rgb",
                    start_time=float(row["start"]),
                    end_time=float(row["end"]),
                    raw_label=raw_label,
                    label=map_omnifall_label(raw_label, str(row["path"])),
                    split=canonical_split,
                )
            )
    return records


def _load_labels_dataset(config: str):
    from datasets import load_dataset

    try:
        return load_dataset(
            "simplexsigil2/omnifall",
            config,
            trust_remote_code=True,
        )
    except Exception as original_error:
        from huggingface_hub import snapshot_download

        metadata_root = Path(
            snapshot_download(
                repo_id="simplexsigil2/omnifall",
                repo_type="dataset",
                allow_patterns=[
                    "omnifall_builder.py",
                    "README.md",
                    "labels/of-syn.csv",
                    "splits/syn/random/*.csv",
                    "videos/metadata.csv",
                ],
            )
        )
        builder = metadata_root / "omnifall_builder.py"
        if not builder.is_file():
            raise RuntimeError(
                "OmniFall metadata snapshot is missing omnifall_builder.py"
            ) from original_error
        return load_dataset(
            str(builder),
            config,
            trust_remote_code=True,
        )


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.with_video:
            import omnifall

            dataset = omnifall.load(args.config, video=True)
        else:
            dataset = _load_labels_dataset(args.config)
    except ImportError as exc:
        package = "omnifall" if args.with_video else "datasets"
        raise RuntimeError(
            f"Install the optional dataset dependency first: pip install {package}"
        ) from exc

    video_root = Path(args.video_root) if args.video_root else None
    records = records_from_splits(
        dataset,
        config=args.config,
        video_root=video_root,
        max_videos=args.max_videos,
        require_video=args.require_video,
    )
    report = validate_manifest(records)
    output = Path(args.output)
    write_manifest(output, records)
    print(f"Wrote {len(records)} segments to {output.resolve()}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
