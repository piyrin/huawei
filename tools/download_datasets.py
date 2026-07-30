from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


OMNIFALL_REPO = "simplexsigil2/omnifall"
OMNIFALL_ARCHIVE = "data_files/omnifall-synthetic_av1.tar"
OMNIFALL_ARCHIVE_BYTES = 9_716_480_000
KAGGLE_REPO = "payutch/fall-video-dataset"
THERMAL_MANNEQUIN_REPO = "ivannikolov/thermal-mannequin-fall-image-dataset"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the approved OmniFall and Kaggle datasets."
    )
    subparsers = parser.add_subparsers(dest="dataset", required=True)

    omnifall = subparsers.add_parser("omnifall-of-syn")
    omnifall.add_argument(
        "--root",
        default="data/raw/omnifall",
    )
    omnifall.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep the 9.7GB tar after successful extraction",
    )

    kaggle = subparsers.add_parser("kaggle-fall-video")
    kaggle.add_argument(
        "--root",
        default="data/raw/kaggle_fall_video",
    )

    thermal = subparsers.add_parser("thermal-mannequin")
    thermal.add_argument(
        "--root",
        default="data/raw/thermal_mannequin",
    )
    return parser


def _safe_members(archive: tarfile.TarFile, destination: Path):
    root = destination.resolve()
    for member in archive:
        relative = Path(member.name)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe archive member: {member.name}")
        target = (destination / relative).resolve()
        if root not in target.parents and target != root:
            raise RuntimeError(f"Archive path escapes target: {member.name}")
        yield member


def _video_count(path: Path) -> int:
    return sum(
        1
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in VIDEO_EXTENSIONS
    )


def download_omnifall(root: Path, keep_archive: bool) -> dict[str, object]:
    from huggingface_hub import hf_hub_download

    root.mkdir(parents=True, exist_ok=True)
    video_root = root / "videos"
    existing = _video_count(video_root) if video_root.is_dir() else 0
    if existing >= 12_000:
        return {
            "dataset": "OmniFall OF-Syn",
            "status": "already_complete",
            "video_root": str(video_root.resolve()),
            "videos": existing,
        }

    local_archive = root / Path(OMNIFALL_ARCHIVE).name
    if (
        local_archive.is_file()
        and local_archive.stat().st_size == OMNIFALL_ARCHIVE_BYTES
    ):
        archive_path = local_archive
    else:
        cache_dir = root / ".hf_cache"
        print(
            "Downloading OmniFall OF-Syn archive (~9.7GB, resumable)...",
            flush=True,
        )
        archive_path = Path(
            hf_hub_download(
                repo_id=OMNIFALL_REPO,
                filename=OMNIFALL_ARCHIVE,
                repo_type="dataset",
                cache_dir=cache_dir,
            )
        )
    print(f"Archive ready: {archive_path}", flush=True)
    video_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r") as archive:
        archive.extractall(
            video_root,
            members=_safe_members(archive, video_root),
            filter="data",
        )
    count = _video_count(video_root)
    if count < 12_000:
        raise RuntimeError(
            f"Expected at least 12,000 OF-Syn videos, found {count}"
        )

    archive_removed = False
    if not keep_archive:
        try:
            archive_path.unlink()
            archive_removed = True
        except OSError:
            pass
    return {
        "dataset": "OmniFall OF-Syn",
        "status": "downloaded",
        "video_root": str(video_root.resolve()),
        "videos": count,
        "archive_removed": archive_removed,
    }


def download_kaggle(root: Path) -> dict[str, object]:
    import kagglehub

    root.mkdir(parents=True, exist_ok=True)
    existing = _video_count(root)
    if existing:
        return {
            "dataset": "Kaggle Fall Video Dataset",
            "status": "already_present",
            "video_root": str(root.resolve()),
            "videos": existing,
        }
    print("Downloading Kaggle Fall Video Dataset...", flush=True)
    resolved = Path(
        kagglehub.dataset_download(
            KAGGLE_REPO,
            output_dir=str(root),
        )
    )
    count = _video_count(root)
    if not count:
        count = _video_count(resolved)
    if not count:
        raise RuntimeError("Kaggle download completed but no videos were found")
    return {
        "dataset": "Kaggle Fall Video Dataset",
        "status": "downloaded",
        "video_root": str(root.resolve()),
        "resolved_path": str(resolved.resolve()),
        "videos": count,
    }


def download_thermal_mannequin(root: Path) -> dict[str, object]:
    import kagglehub

    root.mkdir(parents=True, exist_ok=True)
    existing = _video_count(root)
    if existing:
        return {
            "dataset": "Thermal Mannequin Fall Image Dataset",
            "status": "already_present",
            "video_root": str(root.resolve()),
            "videos": existing,
        }
    print("Downloading Thermal Mannequin Fall Image Dataset...", flush=True)
    resolved = Path(
        kagglehub.dataset_download(
            THERMAL_MANNEQUIN_REPO,
            output_dir=str(root),
        )
    )
    count = _video_count(root)
    if not count:
        count = _video_count(resolved)
    if not count:
        raise RuntimeError(
            "Thermal mannequin download completed but no videos were found. "
            "The dataset may have been restructured — check its Kaggle page."
        )
    return {
        "dataset": "Thermal Mannequin Fall Image Dataset",
        "status": "downloaded",
        "video_root": str(root.resolve()),
        "resolved_path": str(resolved.resolve()),
        "videos": count,
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.dataset == "omnifall-of-syn":
        result = download_omnifall(Path(args.root), args.keep_archive)
    elif args.dataset == "thermal-mannequin":
        result = download_thermal_mannequin(Path(args.root))
    else:
        result = download_kaggle(Path(args.root))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
