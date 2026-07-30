from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch resumable, collision-free pose-cache shards."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/competition.yaml")
    parser.add_argument("--log-dir", default="outputs/formal/pose_shards")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--pose-batch-size", type=int, default=8)
    parser.add_argument("--augment-train-copies", type=int, default=1)
    parser.add_argument(
        "--eval-variants",
        default="grayscale,low_light,noise,occlusion",
    )
    parser.add_argument("--minimum-coverage", type=float, default=0.70)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.shards < 1:
        raise ValueError("shards must be at least 1")
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    processes: list[dict[str, object]] = []
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for shard_index in range(args.shards):
        output_log = log_dir / f"shard_{shard_index:02d}.out.log"
        error_log = log_dir / f"shard_{shard_index:02d}.err.log"
        rejection_log = (
            log_dir / f"shard_{shard_index:02d}.rejections.jsonl"
        )
        command = [
            sys.executable,
            "tools/extract_pose.py",
            "--manifest",
            args.manifest,
            "--output-dir",
            args.output_dir,
            "--rejection-log",
            str(rejection_log),
            "--config",
            args.config,
            "--max-interpolation-gap",
            "4",
            "--minimum-coverage",
            str(args.minimum_coverage),
            "--augment-train-copies",
            str(args.augment_train_copies),
            "--pose-batch-size",
            str(args.pose_batch_size),
            "--num-shards",
            str(args.shards),
            "--shard-index",
            str(shard_index),
            "--resume",
        ]
        if args.eval_variants:
            command.extend(["--eval-variants", args.eval_variants])
        with output_log.open("w", encoding="utf-8") as stdout_handle, error_log.open(
            "w", encoding="utf-8"
        ) as stderr_handle:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=stdout_handle,
                stderr=stderr_handle,
                creationflags=creation_flags,
            )
        processes.append(
            {
                "shard": shard_index,
                "pid": process.pid,
                "command": command,
                "stdout": str(output_log.resolve()),
                "stderr": str(error_log.resolve()),
                "rejections": str(rejection_log.resolve()),
            }
        )
    status_path = log_dir / "processes.json"
    status_path.write_text(
        json.dumps(processes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(processes, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
