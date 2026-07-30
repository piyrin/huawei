from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import ManifestRecord, validate_manifest, write_manifest


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg"}
LABEL_HINTS = {
    "bend": "bend",
    "bending": "bend",
    "collapsing": "fall",
    "crouch": "bend",
    "crouchingdown": "bend",
    "fall": "fall",
    "falling": "fall",
    "layingdown": "lie",
    "lie": "lie",
    "lying": "lie",
    "occludedfall": "fall",
    "sit": "sit",
    "sitting": "sit",
    "sittingdown": "sit",
    "squat": "bend",
    "squatting": "bend",
    "stand": "normal",
    "standing": "normal",
    "trippingover": "fall",
    "walk": "normal",
    "walking": "normal",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare UNN-6 RGB/IR as an independent evaluation-only manifest."
        )
    )
    parser.add_argument("--root", default="data/raw/unn6")
    parser.add_argument("--output", default="data/manifests/unn6_test.csv")
    parser.add_argument(
        "--rejection-log",
        default="outputs/unn6_rejections.jsonl",
    )
    parser.add_argument(
        "--role",
        choices=("independent-test", "consumed-dev"),
        default="independent-test",
        help=(
            "Use consumed-dev only after the published UNN-6 test has been "
            "consumed. Capture ids c1-c4 become train and c5-c6 validation."
        ),
    )
    return parser


def infer_unn6_modality(path: Path) -> str:
    tokens = {
        token
        for part in path.parts
        for token in re.split(r"[^a-z0-9]+", part.lower())
        if token
    }
    if tokens & {"infrared", "ir"}:
        return "nir"
    if tokens & {"colour", "color", "rgb"}:
        return "rgb"
    raise ValueError(f"UNN-6 modality is not explicit in path: {path}")


def infer_unn6_label(path: Path) -> tuple[str, str]:
    candidates = [
        token
        for part in path.parts
        for token in re.split(r"[^a-z]+", part.lower())
        if token in LABEL_HINTS
    ]
    unique = sorted({LABEL_HINTS[token] for token in candidates})
    if len(unique) != 1:
        raise ValueError(
            f"UNN-6 path must identify exactly one canonical action: {path}"
        )
    raw = next(
        token
        for part in reversed(path.parts)
        for token in re.split(r"[^a-z]+", part.lower())
        if token in LABEL_HINTS
    )
    return raw, unique[0]


def infer_capture_id(path: Path) -> str:
    match = re.search(r"(?:^|[_-])c([1-6])(?:[_.-]|$)", path.name, re.I)
    if not match:
        raise ValueError(f"UNN-6 capture id c1-c6 is missing: {path}")
    return f"c{match.group(1)}"


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.root)
    videos = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    records: list[ManifestRecord] = []
    rejections: list[dict[str, object]] = []
    for video in videos:
        try:
            modality = infer_unn6_modality(video)
            raw_label, label = infer_unn6_label(video)
            capture_id = infer_capture_id(video)
        except ValueError as exc:
            rejections.append(
                {"video": str(video.resolve()), "reason": str(exc)}
            )
            continue
        records.append(
            ManifestRecord(
                dataset=(
                    "unn6:independent-evaluation"
                    if args.role == "independent-test"
                    else "unn6:consumed-diagnostic-dev"
                ),
                video_path=str(video.resolve()),
                subject_id=capture_id,
                camera_id="kinect_v2",
                modality=modality,
                start_time=None,
                end_time=None,
                raw_label=raw_label,
                label=label,
                split=(
                    "test"
                    if args.role == "independent-test"
                    else (
                        "val"
                        if capture_id in {"c5", "c6"}
                        else "train"
                    )
                ),
            )
        )
    if not records:
        raise RuntimeError("No unambiguous UNN-6 RGB/IR clips were found")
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
                "training_use": args.role == "consumed-dev",
                "evaluation_role": args.role,
                "redistribute_raw_data": False,
                "license_status": "not_explicitly_declared",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
