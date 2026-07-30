from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the reproducible competition training and evaluation chain."
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Use existing pose caches and start from sequence construction",
    )
    parser.add_argument(
        "--skip-manifests",
        action="store_true",
        help="Use existing canonical manifests without refreshing remote metadata",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        help="Optional bounded integration run; omit for the full official data",
    )
    return parser


def _run(name: str, arguments: list[str]) -> None:
    print(f"\n===== {name} =====", flush=True)
    print(" ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=PROJECT_ROOT, check=True)


def _python(*arguments: str) -> list[str]:
    return [sys.executable, *arguments]


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal pipeline requires CUDA for pose extraction")
    print(
        json.dumps(
            {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "max_videos": args.max_videos,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    _run(
        "Environment capture",
        _python(
            "tools/capture_environment.py",
            "--output",
            "outputs/formal/environment.json",
        ),
    )

    benchmark_video = Path("outputs/formal/benchmark_1080p.mp4")
    if not benchmark_video.is_file():
        _run(
            "1080P benchmark clip",
            _python(
                "tools/create_benchmark_video.py",
                "--source",
                "data/raw/pilot/fall_detection_9.mp4",
                "--output",
                str(benchmark_video),
                "--width",
                "1920",
                "--height",
                "1080",
                "--max-frames",
                "360",
            ),
        )

    if not args.skip_manifests:
        _run(
            "OmniFall manifest",
            _python(
                "tools/prepare_omnifall.py",
                "--config",
                "of-syn",
                "--video-root",
                "data/raw/omnifall/videos",
                "--require-video",
                "--output",
                "data/manifests/omnifall_of_syn.csv",
                *(
                    ["--max-videos", str(args.max_videos)]
                    if args.max_videos is not None
                    else []
                ),
            ),
        )
        _run(
            "Kaggle external-test manifest",
            _python(
                "tools/prepare_kaggle.py",
                "--input-dir",
                "data/raw/kaggle_fall_video",
                "--output",
                "data/manifests/kaggle_fall_video.csv",
            ),
        )
    else:
        for required_manifest in (
            Path("data/manifests/omnifall_of_syn.csv"),
            Path("data/manifests/kaggle_fall_video.csv"),
        ):
            if not required_manifest.is_file():
                raise FileNotFoundError(required_manifest)

    if not args.skip_extraction:
        common = [
            "--config",
            "configs/competition.yaml",
            "--max-interpolation-gap",
            "4",
            "--minimum-coverage",
            "0.70",
            "--resume",
        ]
        max_videos = (
            ["--max-videos", str(args.max_videos)]
            if args.max_videos is not None
            else []
        )
        _run(
            "OmniFall pose cache",
            _python(
                "tools/extract_pose.py",
                "--manifest",
                "data/manifests/omnifall_of_syn.csv",
                "--output-dir",
                "data/pose_cache/omnifall",
                "--rejection-log",
                "outputs/formal/omnifall_pose_rejections.jsonl",
                "--augment-train-copies",
                "1",
                *common,
                "--eval-variants",
                "grayscale,low_light,noise,occlusion",
                *max_videos,
            ),
        )
        _run(
            "Kaggle pose cache",
            _python(
                "tools/extract_pose.py",
                "--manifest",
                "data/manifests/kaggle_fall_video.csv",
                "--output-dir",
                "data/pose_cache/kaggle",
                "--rejection-log",
                "outputs/formal/kaggle_pose_rejections.jsonl",
                *common,
                *max_videos,
            ),
        )

    _run(
        "Pose-cache quality summary",
        _python(
            "tools/summarize_pose_cache.py",
            "--input-dir",
            "data/pose_cache/omnifall",
            "--input-dir",
            "data/pose_cache/kaggle",
            "--rejection-glob",
            "outputs/formal/omnifall_pose_shards12final/*.rejections.jsonl",
            "--rejection-glob",
            "outputs/formal/kaggle_pose_shards12/*.rejections.jsonl",
            "--output",
            "outputs/formal/pose_cache_summary.json",
        ),
    )
    _run(
        "Sequence construction",
        _python(
            "tools/build_sequences.py",
            "--input-dir",
            "data/pose_cache/omnifall",
            "--input-dir",
            "data/pose_cache/kaggle",
            "--output",
            "data/features/omnifall_sequences.npz",
            "--summary",
            "outputs/formal/dataset_summary.json",
            "--window-size",
            "32",
            "--stride",
            "8",
            "--minimum-coverage",
            "0.70",
            "--augment-train-copies",
            "1",
            "--seed",
            "42",
        ),
    )
    _run(
        "No-augmentation TCN ablation",
        _python(
            "tools/train_tcn.py",
            "--dataset",
            "data/features/omnifall_sequences.npz",
            "--output",
            "models/temporal/tcn_no_aug.pt",
            "--history",
            "outputs/formal/training_no_aug_summary.json",
            "--epochs",
            "80",
            "--patience",
            "10",
            "--channels",
            "64",
            "--seeds",
            "42,52,62",
            "--device",
            "cuda:0",
            "--minimum-fall-recall",
            "0.90",
            "--original-only",
        ),
    )
    _run(
        "Augmented TCN training",
        _python(
            "tools/train_tcn.py",
            "--dataset",
            "data/features/omnifall_sequences.npz",
            "--output",
            "models/temporal/tcn.pt",
            "--history",
            "outputs/formal/training_summary.json",
            "--epochs",
            "80",
            "--patience",
            "10",
            "--channels",
            "64",
            "--seeds",
            "42,52,62",
            "--device",
            "cuda:0",
            "--minimum-fall-recall",
            "0.90",
        ),
    )
    _run(
        "Deterministic TCN repeat",
        _python(
            "tools/train_tcn.py",
            "--dataset",
            "data/features/omnifall_sequences.npz",
            "--output",
            "outputs/formal/reproducibility/tcn_repeat.pt",
            "--history",
            "outputs/formal/reproducibility/training_repeat_summary.json",
            "--epochs",
            "80",
            "--patience",
            "10",
            "--channels",
            "64",
            "--seeds",
            "42,52,62",
            "--device",
            "cuda:0",
            "--minimum-fall-recall",
            "0.90",
        ),
    )
    _run(
        "Seed reproducibility comparison",
        _python(
            "tools/compare_checkpoints.py",
            "--left-template",
            "models/temporal/tcn_seed{seed}.pt",
            "--right-template",
            "outputs/formal/reproducibility/tcn_repeat_seed{seed}.pt",
            "--seeds",
            "42,52,62",
            "--output",
            "outputs/formal/reproducibility_report.json",
        ),
    )
    _run(
        "Formal evaluation and ablation",
        _python(
            "tools/evaluate.py",
            "--dataset",
            "data/features/omnifall_sequences.npz",
            "--checkpoint",
            "models/temporal/tcn.pt",
            "--baseline-checkpoint",
            "models/temporal/tcn_no_aug.pt",
            "--split",
            "test",
            "--output",
            "outputs/formal/metrics.json",
            "--device",
            "cuda:0",
            "--minimum-fall-recall",
            "0.90",
        ),
    )
    _run(
        "TCN ONNX export",
        _python(
            "tools/export_tcn_onnx.py",
            "--checkpoint",
            "models/temporal/tcn.pt",
            "--output",
            "models/temporal/tcn.onnx",
            "--report",
            "outputs/formal/tcn_onnx_validation.json",
            "--verify",
        ),
    )
    if not Path("models/pose/yolov8n-pose.onnx").is_file():
        _run(
            "Pose ONNX export",
            _python(
                "tools/export_onnx.py",
                "--model",
                "models/pose/yolov8n-pose.pt",
                "--image-size",
                "512",
            ),
        )
    _run(
        "Pose ONNX validation",
        _python(
            "tools/validate_pose_onnx.py",
            "--pytorch",
            "models/pose/yolov8n-pose.pt",
            "--onnx",
            "models/pose/yolov8n-pose.onnx",
            "--image",
            str(benchmark_video),
            "--output",
            "outputs/formal/pose_onnx_validation.json",
        ),
    )
    _run(
        "RKNN INT8 calibration set",
        _python(
            "tools/prepare_rknn_calibration.py",
            "--manifest",
            "data/manifests/omnifall_of_syn.csv",
            "--output-dir",
            "deploy/rknn/calibration_images",
            "--list",
            "deploy/rknn/calibration.txt",
            "--max-images",
            "256",
        ),
    )
    _run(
        "1080P CPU/GPU benchmark",
        _python(
            "tools/benchmark_pipeline.py",
            "--source",
            "outputs/formal/benchmark_1080p.mp4",
            "--devices",
            "cpu,cuda:0",
            "--source-note",
            "720P regression video upscaled to 1080P for input-resolution timing",
            "--max-frames",
            "300",
            "--warmup-frames",
            "20",
            "--output",
            "outputs/formal/pipeline_benchmark.json",
        ),
    )
    _run(
        "Model profile",
        _python(
            "tools/profile_models.py",
            "--pose",
            "models/pose/yolov8n-pose.pt",
            "--temporal",
            "models/temporal/tcn.pt",
            "--pose-onnx",
            "models/pose/yolov8n-pose.onnx",
            "--temporal-onnx",
            "models/temporal/tcn.onnx",
            "--output",
            "outputs/formal/model_profile.json",
        ),
    )
    _run(
        "Formal report figures",
        _python(
            "tools/generate_report_assets.py",
            "--metrics",
            "outputs/formal/metrics.json",
            "--training",
            "outputs/formal/training_summary.json",
            "--benchmark",
            "outputs/formal/pipeline_benchmark.json",
            "--output-dir",
            "docs/figures/formal",
        ),
    )
    _run(
        "Evidence-backed compliance matrix",
        _python(
            "tools/generate_compliance_matrix.py",
            "--profile",
            "outputs/formal/model_profile.json",
            "--metrics",
            "outputs/formal/metrics.json",
            "--infrared-metrics",
            "outputs/formal/infrared_metrics.json",
            "--rknn-benchmark",
            "outputs/formal/rknn_benchmark.json",
            "--continuous-adl",
            "outputs/formal/continuous_adl_metrics.json",
            "--output",
            "outputs/formal/compliance_status.json",
        ),
    )
    _run(
        "Final competition gate report",
        _python(
            "tools/check_competition_gate.py",
            "--allow-incomplete",
            "--output",
            "outputs/formal/final_gate.json",
        ),
    )
    print("\nFormal pipeline completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
