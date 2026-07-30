from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a static ONNX pose model to RKNN."
    )
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", default="rk3588")
    parser.add_argument(
        "--calibration-list",
        help="Text file containing one representative image path per line",
    )
    parser.add_argument("--fp16", action="store_true")
    return parser


def ensure_success(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"RKNN operation failed: {operation} ({code})")


def main() -> int:
    args = build_parser().parse_args()
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise RuntimeError(
            "Run this tool in the matching RKNN-Toolkit2 Ubuntu environment"
        ) from exc

    if not args.fp16 and not args.calibration_list:
        raise ValueError("--calibration-list is required for INT8 conversion")

    rknn = RKNN(verbose=True)
    try:
        ensure_success(
            rknn.config(
                mean_values=[[0, 0, 0]],
                std_values=[[255, 255, 255]],
                target_platform=args.target,
            ),
            "config",
        )
        ensure_success(rknn.load_onnx(model=args.onnx), "load_onnx")
        ensure_success(
            rknn.build(
                do_quantization=not args.fp16,
                dataset=args.calibration_list,
            ),
            "build",
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        ensure_success(rknn.export_rknn(str(output)), "export_rknn")
    finally:
        rknn.release()

    print(f"RKNN model written to: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
