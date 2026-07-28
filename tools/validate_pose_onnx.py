from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_CONFIG = PROJECT_ROOT / "outputs" / ".ultralytics"
MPL_CONFIG = PROJECT_ROOT / "outputs" / ".matplotlib"
YOLO_CONFIG.mkdir(parents=True, exist_ok=True)
MPL_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate raw YOLO pose outputs between PyTorch and ONNX."
    )
    parser.add_argument(
        "--pytorch",
        default="models/pose/yolov8n-pose.pt",
    )
    parser.add_argument(
        "--onnx",
        default="models/pose/yolov8n-pose.onnx",
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--output",
        default="outputs/formal/pose_onnx_validation.json",
    )
    parser.add_argument(
        "--maximum-error",
        type=float,
        default=2e-3,
        help=(
            "Maximum absolute raw-output difference allowed between the "
            "PyTorch and ONNX FP32 backends."
        ),
    )
    return parser


def _letterbox(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - resized.shape[0]) // 2
    left = (size - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None] / 255.0).astype(
        np.float32
    )


def _load_image(path: str) -> np.ndarray:
    image = cv2.imread(path)
    if image is not None:
        return image
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(path)
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot read a frame from: {path}")
        return frame
    finally:
        capture.release()


def main() -> int:
    args = build_parser().parse_args()
    image = _load_image(args.image)
    tensor = _letterbox(image, args.image_size)

    from ultralytics import YOLO

    model = YOLO(args.pytorch).model.float().eval()
    with torch.inference_mode():
        torch_result = model(torch.from_numpy(tensor))
    if isinstance(torch_result, (tuple, list)):
        torch_result = torch_result[0]
    torch_output = torch_result.detach().cpu().numpy()

    session = ort.InferenceSession(
        args.onnx,
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(
        None,
        {session.get_inputs()[0].name: tensor},
    )[0]
    absolute = np.abs(torch_output - onnx_output)
    report = {
        "pytorch": str(Path(args.pytorch).resolve()),
        "onnx": str(Path(args.onnx).resolve()),
        "image": str(Path(args.image).resolve()),
        "input_shape": list(tensor.shape),
        "output_shape": list(torch_output.shape),
        "maximum_absolute_error": float(absolute.max()),
        "mean_absolute_error": float(absolute.mean()),
        "maximum_allowed_error": args.maximum_error,
        "consistent": float(absolute.max()) <= args.maximum_error,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["consistent"]:
        raise RuntimeError("Pose ONNX output exceeded the allowed error")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
