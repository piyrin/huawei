from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline
from fall_detector.video_io import EventLogger, VideoReader, VideoWriter
from fall_detector.visualization import Visualizer


def parse_source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the fall-detection MVP on a video or camera."
    )
    parser.add_argument("--source", required=True, help="Video path or camera ID")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--output", default="outputs/demo_result.mp4")
    parser.add_argument("--events", default="outputs/events.jsonl")
    parser.add_argument("--model", help="Override pose.model from the config")
    parser.add_argument(
        "--backend",
        choices=("ultralytics", "onnx", "rknn"),
        help="Override runtime.backend from the config",
    )
    parser.add_argument(
        "--modality",
        choices=("auto", "rgb", "ir"),
        help="Override video.modality from the config",
    )
    parser.add_argument("--display", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and config without loading a model",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.model:
        config["pose"]["model"] = args.model
    if args.backend:
        config["runtime"]["backend"] = args.backend
    if args.modality:
        config["video"]["modality"] = args.modality

    if args.dry_run:
        print("Configuration is valid.")
        print(f"Backend: {config['runtime']['backend']}")
        print(f"Model: {config['pose']['model']}")
        return 0

    pipeline = build_pipeline(config)
    reader = VideoReader(
        source=parse_source(args.source),
        sample_fps=config["video"]["sample_fps"],
    )
    writer = VideoWriter(args.output, fps=reader.output_fps)
    event_logger = EventLogger(args.events)
    visualizer = Visualizer(
        keypoint_confidence=config["features"]["keypoint_confidence"]
    )

    try:
        for _, timestamp, frame in reader:
            result = pipeline.process_frame(frame, timestamp)
            rendered = visualizer.draw(frame, result)
            writer.write(rendered)
            for decision in result.decisions:
                event_logger.log(decision)

            if args.display:
                cv2.imshow("Fall Detection MVP", rendered)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        reader.close()
        writer.close()
        event_logger.close()
        pipeline.close()
        cv2.destroyAllWindows()

    print(f"Video written to: {Path(args.output).resolve()}")
    print(f"Events written to: {Path(args.events).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
