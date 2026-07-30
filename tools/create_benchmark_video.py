from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a fixed-resolution regression clip for benchmarking."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--max-frames", type=int, default=360)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    capture = cv2.VideoCapture(args.source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot create output: {output}")
    frames = 0
    try:
        while frames < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            resized = cv2.resize(
                frame,
                (args.width, args.height),
                interpolation=cv2.INTER_LINEAR,
            )
            writer.write(resized)
            frames += 1
    finally:
        capture.release()
        writer.release()
    if not frames:
        raise RuntimeError("No frames were written")
    print(f"Wrote {frames} frames at {args.width}x{args.height}: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
