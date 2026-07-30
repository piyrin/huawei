from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.factory import build_pipeline
from fall_detector.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure confirmed false alarms on continuous ADL video."
    )
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument(
        "--output", default="outputs/formal/continuous_adl_metrics.json"
    )
    parser.add_argument("--minimum-hours", type=float, default=1.0)
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument(
        "--evaluation-role",
        choices=("development-diagnostic", "frozen-independent-holdout"),
        default="development-diagnostic",
    )
    parser.add_argument(
        "--real-video",
        action="store_true",
        help="Assert that every source is real captured video, not a splice.",
    )
    parser.add_argument(
        "--metadata",
        help=(
            "JSON with a sources list containing source, person_id, scene_id "
            "and contains_fall=false. Required for a formal frozen gate."
        ),
    )
    return parser


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    paths = (
        [path]
        if path.is_file()
        else sorted(item for item in path.rglob("*") if item.is_file())
    )
    for item in paths:
        if path.is_dir():
            digest.update(
                item.relative_to(path).as_posix().encode("utf-8")
            )
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _load_metadata(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("sources", [])
    return {
        str(Path(row["source"]).resolve()).lower(): row
        for row in rows
    }


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    pipeline = build_pipeline(config)
    metadata = _load_metadata(args.metadata)
    source_reports = []
    total_duration = 0.0
    total_alarms = 0
    metadata_valid = True
    try:
        for source in args.source:
            resolved_source = Path(source).resolve()
            source_metadata = metadata.get(str(resolved_source).lower())
            source_metadata_valid = bool(
                source_metadata
                and source_metadata.get("person_id")
                and source_metadata.get("scene_id")
                and source_metadata.get("contains_fall") is False
            )
            metadata_valid = metadata_valid and source_metadata_valid
            reader = VideoReader(
                source,
                sample_fps=config["video"]["sample_fps"],
                directory_fps=config["video"].get("directory_fps", 25.0),
            )
            last_timestamp = 0.0
            alarms = 0
            frames = 0
            pipeline.reset()
            try:
                for _, timestamp, frame in reader:
                    result = pipeline.process_frame(frame, timestamp)
                    alarms += sum(
                        decision.alarm_triggered
                        for decision in result.decisions
                    )
                    last_timestamp = timestamp
                    frames += 1
            finally:
                reader.close()
            duration = (
                0.0
                if frames == 0
                else last_timestamp + 1.0 / max(reader.output_fps, 1e-6)
            )
            total_duration += duration
            total_alarms += alarms
            source_reports.append(
                {
                    "source": str(resolved_source),
                    "sha256": _sha256_path(resolved_source),
                    "width": reader.width,
                    "height": reader.height,
                    "frames": frames,
                    "duration_s": duration,
                    "confirmed_false_alarms": alarms,
                    "person_id": (
                        source_metadata.get("person_id")
                        if source_metadata
                        else None
                    ),
                    "scene_id": (
                        source_metadata.get("scene_id")
                        if source_metadata
                        else None
                    ),
                    "contains_fall": (
                        source_metadata.get("contains_fall")
                        if source_metadata
                        else None
                    ),
                    "metadata_valid": source_metadata_valid,
                }
            )
    finally:
        pipeline.close()
    hours = total_duration / 3600.0
    if hours < args.minimum_hours and not args.allow_short:
        raise RuntimeError(
            f"Only {hours:.3f} hours were evaluated; "
            f"{args.minimum_hours:.3f} are required"
        )
    false_alarms_per_hour = (
        float("inf") if hours <= 0.0 else total_alarms / hours
    )
    report = {
        "schema_version": 2,
        "protocol": "continuous_adl_v2",
        "evaluation_role": args.evaluation_role,
        "real_video": bool(args.real_video),
        "metadata_valid": metadata_valid,
        "sources": source_reports,
        "total_hours": hours,
        "confirmed_false_alarms": total_alarms,
        "false_alarms_per_hour": false_alarms_per_hour,
        "gate_le_1_per_hour": (
            args.evaluation_role == "frozen-independent-holdout"
            and bool(args.real_video)
            and metadata_valid
            and hours >= args.minimum_hours
            and false_alarms_per_hour <= 1.0
        ),
        "minimum_hours": args.minimum_hours,
        "config": str(Path(args.config).resolve()),
        "config_sha256": _sha256_path(Path(args.config).resolve()),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
