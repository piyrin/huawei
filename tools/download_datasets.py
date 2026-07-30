from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path


OMNIFALL_REPO = "simplexsigil2/omnifall"
OMNIFALL_ARCHIVE = "data_files/omnifall-synthetic_av1.tar"
OMNIFALL_ARCHIVE_BYTES = 9_716_480_000
KAGGLE_REPO = "payutch/fall-video-dataset"
GMDCSA24_URL = (
    "https://zenodo.org/records/13354453/files/"
    "ekramalam%2FGMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-"
    "v2.1.zip?download=1"
)
GMDCSA24_MD5 = "3d36f2c5c1a666b99639e4e9fd843efb"
URFD_BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data"
UNN6_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1wYUIOLvQ5wrRMcuTPaDSkk3BK6uGYYSG&export=download&confirm=t"
)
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

    gmdcsa = subparsers.add_parser("gmdcsa24")
    gmdcsa.add_argument("--root", default="data/raw/gmdcsa24")
    gmdcsa.add_argument("--url", default=GMDCSA24_URL)
    gmdcsa.add_argument("--keep-archive", action="store_true")

    urfd = subparsers.add_parser("urfd-rgb")
    urfd.add_argument("--root", default="data/raw/urfd")
    urfd.add_argument("--base-url", default=URFD_BASE_URL)
    urfd.add_argument("--keep-archives", action="store_true")
    urfd.add_argument(
        "--limit",
        type=int,
        help="Download the first N fall and ADL sequences for smoke tests",
    )

    unn6 = subparsers.add_parser("unn6")
    unn6.add_argument("--root", default="data/raw/unn6")
    unn6.add_argument("--url", default=UNN6_URL)
    unn6.add_argument("--keep-archive", action="store_true")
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(
    url: str,
    destination: Path,
    *,
    expected_md5: str | None = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.is_file():
        if expected_md5 and _md5(destination) == expected_md5.lower():
            return
        if partial.exists():
            raise RuntimeError(
                "Both an invalid final archive and a partial archive exist: "
                f"{destination}, {partial}"
            )
        destination.replace(partial)
    existing = partial.stat().st_size if partial.is_file() else 0
    headers = {"User-Agent": "fall-detector-dataset-downloader/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(
        url,
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        partial_response = int(response.status) == 206
        mode = "ab" if existing and partial_response else "wb"
        downloaded = existing if mode == "ab" else 0
        with partial.open(mode) as handle:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                handle.write(block)
                downloaded += len(block)
                print(
                    f"downloaded {destination.name}: "
                    f"{downloaded / (1024 * 1024):.1f} MiB",
                    flush=True,
                )
    if expected_md5:
        actual_md5 = _md5(partial)
        if actual_md5 != expected_md5.lower():
            raise RuntimeError(
                f"Incomplete or corrupt download for {destination.name}: "
                f"expected md5 {expected_md5.lower()}, got {actual_md5}. "
                f"Partial file kept at {partial}"
            )
    partial.replace(destination)


def _safe_zip_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with zipfile.ZipFile(archive) as payload:
        for item in payload.infolist():
            relative = Path(item.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Unsafe archive member: {item.filename}")
            target = (destination / relative).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(
                    f"Archive path escapes target: {item.filename}"
                )
        payload.extractall(destination)


def _write_source_record(
    root: Path,
    *,
    dataset: str,
    source: str,
    license_name: str,
    files: list[Path],
    note: str,
) -> Path:
    record = {
        "schema_version": 1,
        "dataset": dataset,
        "source": source,
        "license": license_name,
        "redistribute_raw_data": False,
        "note": note,
        "files": [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
            if path.is_file()
        ],
    }
    destination = root / "source_record.json"
    destination.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return destination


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


def download_gmdcsa24(
    root: Path,
    url: str,
    keep_archive: bool,
) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    if len(list(root.rglob("*.mp4"))) >= 100:
        return {
            "dataset": "GMDCSA24 v2.1",
            "status": "already_present",
            "root": str(root.resolve()),
            "videos": len(list(root.rglob("*.mp4"))),
        }
    archive = root / "gmdcsa24-v2.1.zip"
    _download(url, archive, expected_md5=GMDCSA24_MD5)
    _safe_zip_extract(archive, root)
    videos = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not videos:
        raise RuntimeError("GMDCSA24 archive contains no video files")
    source_record = _write_source_record(
        root,
        dataset="GMDCSA24 v2.1",
        source=url,
        license_name="MIT (dataset repository)",
        files=[archive],
        note=(
            "RGB-only use. Subject identity is retained for leakage-safe "
            "splits. Raw data is not redistributed with this repository."
        ),
    )
    if not keep_archive:
        archive.unlink(missing_ok=True)
    return {
        "dataset": "GMDCSA24 v2.1",
        "status": "downloaded",
        "root": str(root.resolve()),
        "videos": len(videos),
        "source_record": str(source_record.resolve()),
    }


def download_urfd_rgb(
    root: Path,
    base_url: str,
    keep_archives: bool,
    limit: int | None,
) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    count = 30 if limit is None else max(1, min(30, limit))
    adl_count = 40 if limit is None else max(1, min(40, limit))
    archives: list[Path] = []
    extracted = 0
    for prefix, sequence_count in (("fall", count), ("adl", adl_count)):
        for sequence in range(1, sequence_count + 1):
            name = f"{prefix}-{sequence:02d}-cam0-rgb.zip"
            archive = root / "archives" / name
            destination = root / name.removesuffix(".zip")
            if not destination.is_dir():
                if not archive.is_file():
                    _download(f"{base_url}/{name}", archive)
                destination.mkdir(parents=True, exist_ok=True)
                _safe_zip_extract(archive, destination)
            images = list(destination.rglob("*.png"))
            if not images:
                raise RuntimeError(f"No RGB PNG frames found in {name}")
            extracted += 1
            archives.append(archive)
            if not keep_archives:
                archive.unlink(missing_ok=True)
    annotation_files: list[Path] = []
    for name in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        destination = root / name
        if not destination.is_file():
            _download(f"{base_url}/{name}", destination)
        annotation_files.append(destination)
    source_record = _write_source_record(
        root,
        dataset="UR Fall Detection Dataset",
        source=base_url,
        license_name="CC BY-NC-SA 4.0",
        files=[*archives, *annotation_files],
        note=(
            "Only camera-0 RGB frames are model inputs. Depth and "
            "accelerometer files are neither downloaded nor consumed. "
            "Official posture labels are annotation metadata only."
        ),
    )
    return {
        "dataset": "UR Fall Detection Dataset",
        "status": "downloaded",
        "root": str(root.resolve()),
        "sequences": extracted,
        "source_record": str(source_record.resolve()),
    }


def download_unn6(
    root: Path,
    url: str,
    keep_archive: bool,
) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    videos = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not videos:
        archive = root / "unn6.zip"
        if not archive.is_file():
            _download(url, archive)
        _safe_zip_extract(archive, root)
        videos = [
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ]
        source_record = _write_source_record(
            root,
            dataset="UNN-6",
            source=url,
            license_name="Copyrighted academic dataset; no explicit license",
            files=[archive],
            note=(
                "Independent RGB/IR evaluation only. Not used for training "
                "and raw clips must not be redistributed."
            ),
        )
        if not keep_archive:
            archive.unlink(missing_ok=True)
    else:
        source_record = root / "source_record.json"
    if not videos:
        raise RuntimeError("UNN-6 archive contains no video clips")
    return {
        "dataset": "UNN-6",
        "status": "downloaded",
        "root": str(root.resolve()),
        "videos": len(videos),
        "source_record": str(source_record.resolve()),
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.dataset == "omnifall-of-syn":
        result = download_omnifall(Path(args.root), args.keep_archive)
    elif args.dataset == "kaggle-fall-video":
        result = download_kaggle(Path(args.root))
    elif args.dataset == "gmdcsa24":
        result = download_gmdcsa24(
            Path(args.root),
            args.url,
            args.keep_archive,
        )
    elif args.dataset == "urfd-rgb":
        result = download_urfd_rgb(
            Path(args.root),
            args.base_url.rstrip("/"),
            args.keep_archives,
            args.limit,
        )
    else:
        result = download_unn6(
            Path(args.root),
            args.url,
            args.keep_archive,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
