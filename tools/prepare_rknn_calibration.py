from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.augmentation import augment_frame
from fall_detector.dataset import group_by_video, read_manifest
from fall_detector.infrared import preprocess_infrared_frame
from fall_detector.video_io import VideoReader


VARIANTS = (
    "original",
    "grayscale",
    "low_light",
    "contrast",
    "noise",
    "motion_blur",
    "occlusion",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an INT8 RKNN calibration image list from train videos."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default=".")
    parser.add_argument(
        "--output-dir",
        default="deploy/rknn/calibration_images",
    )
    parser.add_argument(
        "--list",
        default="deploy/rknn/calibration.txt",
    )
    parser.add_argument("--max-images", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _middle_frame(path: Path) -> np.ndarray | None:
    if path.is_dir():
        images = sorted(
            item
            for item in path.iterdir()
            if item.suffix.lower() in VideoReader.IMAGE_SUFFIXES
        )
        if not images:
            return None
        return cv2.imread(str(images[len(images) // 2]), cv2.IMREAD_UNCHANGED)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return None
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
        ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


def main() -> int:
    args = build_parser().parse_args()
    if args.max_images < len(VARIANTS):
        raise ValueError(f"--max-images must be at least {len(VARIANTS)}")
    records = read_manifest(args.manifest)
    grouped = [
        (key, segments)
        for key, segments in group_by_video(records).items()
        if segments[0].split == "train"
    ]
    if not grouped:
        raise RuntimeError("Manifest contains no training videos")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(grouped)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    saved: list[Path] = []
    modality_counts: dict[str, int] = {}
    for index in range(args.max_images):
        (_, relative_path), segments = grouped[index % len(grouped)]
        video = data_root / relative_path
        frame = _middle_frame(video)
        if frame is None:
            continue
        modality = segments[0].modality
        frame = preprocess_infrared_frame(
            frame,
            modality=modality,
            strategy="percentile",
        )
        modality_counts[modality] = modality_counts.get(modality, 0) + 1
        variant = VARIANTS[index % len(VARIANTS)]
        transformed = augment_frame(frame, variant, rng)
        height, width = transformed.shape[:2]
        scale = args.image_size / max(height, width)
        resized = cv2.resize(
            transformed,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full(
            (args.image_size, args.image_size, 3),
            56,
            dtype=np.uint8,
        )
        top = (args.image_size - resized.shape[0]) // 2
        left = (args.image_size - resized.shape[1]) // 2
        canvas[
            top : top + resized.shape[0],
            left : left + resized.shape[1],
        ] = resized
        destination = output_dir / f"{index:04d}_{variant}.jpg"
        if cv2.imwrite(str(destination), canvas):
            saved.append(destination.resolve())
    if len(saved) < len(VARIANTS):
        raise RuntimeError(
            f"Only {len(saved)} calibration images could be created"
        )
    list_path = Path(args.list)
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text(
        "\n".join(str(path) for path in saved) + "\n",
        encoding="utf-8",
    )
    summary = {
        "images": len(saved),
        "image_size": args.image_size,
        "fill_value": 56,
        "modality_counts": modality_counts,
        "variants": list(VARIANTS),
    }
    list_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(saved)} calibration images")
    print(f"Calibration list: {list_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
