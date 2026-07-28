from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture reproducible software and hardware metadata."
    )
    parser.add_argument(
        "--output",
        default="outputs/formal/environment.json",
    )
    parser.add_argument(
        "--tracked-file",
        action="append",
        default=[
            "configs/competition.yaml",
            "models/pose/yolov8n-pose.pt",
        ],
    )
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = build_parser().parse_args()
    packages: dict[str, str | None] = {}
    for name in (
        "numpy",
        "opencv-python",
        "torch",
        "torchvision",
        "ultralytics",
        "onnx",
        "onnxruntime",
        "datasets",
        "kagglehub",
        "python-docx",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    tracked = {}
    for value in args.tracked_file:
        path = Path(value)
        if path.is_file():
            tracked[str(path)] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    cuda = {
        "available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "devices": (
            [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                }
                for index in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else []
        ),
    }
    report = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda": cuda,
        "tracked_files": tracked,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
