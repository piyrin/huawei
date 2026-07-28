from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export an Ultralytics pose checkpoint to static ONNX."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Install Ultralytics before exporting: "
            "pip install -r requirements.txt"
        ) from exc

    model = YOLO(args.model)
    exported = model.export(
        format="onnx",
        imgsz=args.image_size,
        dynamic=False,
        simplify=True,
        opset=args.opset,
        nms=False,
    )
    print(f"ONNX model written to: {Path(exported).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
