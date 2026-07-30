from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.config import load_config
from fall_detector.dataset import ManifestRecord, read_manifest, write_manifest
from fall_detector.infrared import INFRARED_STRATEGIES


DEFAULT_FOLDS = (("c1", "c2"), ("c3", "c4"), ("c5", "c6"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create or execute grouped UNN-6 NIR preprocessing coverage "
            "cross-validation. This is development-only and rejects test data."
        )
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/unn6_consumed_dev.csv",
    )
    parser.add_argument("--base-config", default="configs/competition.yaml")
    parser.add_argument(
        "--output-dir",
        default="outputs/nir_preprocessing_search",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        choices=INFRARED_STRATEGIES,
        help="Repeat to restrict the grid; defaults to all IR strategies.",
    )
    parser.add_argument(
        "--pose-confidence",
        action="append",
        type=float,
        help="Repeat to define the grid; defaults to 0.20 and 0.25.",
    )
    parser.add_argument(
        "--image-size",
        action="append",
        type=int,
        help="Repeat to define the grid; defaults to 384 and 512.",
    )
    parser.add_argument("--pose-batch-size", type=int, default=16)
    parser.add_argument("--max-videos", type=int)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--execute",
        action="store_true",
        help="Run pose extraction. Without this flag only freeze the search plan.",
    )
    execution.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild the ranking from existing candidate caches and logs.",
    )
    return parser


def grouped_folds(
    records: Iterable[ManifestRecord],
) -> list[tuple[str, tuple[str, ...], list[ManifestRecord]]]:
    nir_records = [record for record in records if record.modality == "nir"]
    captures = {record.subject_id.lower() for record in nir_records}
    if not captures:
        raise RuntimeError("No NIR records found")
    folds: list[tuple[str, tuple[str, ...], list[ManifestRecord]]] = []
    for fold_index, requested in enumerate(DEFAULT_FOLDS, start=1):
        validation_captures = tuple(
            capture for capture in requested if capture in captures
        )
        if not validation_captures:
            continue
        selected = [
            replace(record, split="val")
            for record in nir_records
            if record.subject_id.lower() in validation_captures
        ]
        folds.append((f"fold{fold_index}", validation_captures, selected))
    if set().union(*(set(item[1]) for item in folds)) != captures:
        raise RuntimeError(
            "Every NIR capture must belong to exactly one grouped fold"
        )
    return folds


def _candidate_config(
    base: dict[str, object],
    *,
    strategy: str,
    confidence: float,
    image_size: int,
) -> dict[str, object]:
    config = json.loads(json.dumps(base))
    config["video"]["modality"] = "nir"
    config["pose"]["image_size"] = image_size
    config["pose"]["confidence"] = confidence
    config["pose"].setdefault("profiles", {})["nir"] = {
        "image_size": image_size,
        "confidence": confidence,
    }
    config["infrared"]["strategy"] = strategy
    config["infrared"].setdefault("profiles", {})["nir"] = {
        "strategy": strategy,
    }
    return config


def _source_key(value: str | Path) -> str:
    return str(Path(value).resolve()).lower()


def _coverage(
    cache_dir: Path,
    expected_sources: set[str],
    rejection_log: Path,
) -> dict[str, float | int | None]:
    accepted: dict[str, float] = {}
    for path in cache_dir.glob("*.npz"):
        with np.load(path, allow_pickle=False) as payload:
            if str(payload.get("variant", np.asarray("original")).item()) != (
                "original"
            ):
                continue
            source = _source_key(str(payload["video_path"].item()))
            accepted[source] = float(payload["coverage"].item())
    rejected: dict[str, float] = {}
    if rejection_log.is_file():
        for line in rejection_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            source = _source_key(str(row["video_path"]))
            rejected[source] = float(row.get("coverage", 0.0))
    values = [
        accepted.get(source, rejected.get(source, 0.0))
        for source in sorted(expected_sources)
    ]
    accepted_values = [
        accepted[source]
        for source in expected_sources
        if source in accepted
    ]
    return {
        "videos": len(accepted_values),
        "expected_videos": len(expected_sources),
        "rejected_or_missing_videos": (
            len(expected_sources) - len(accepted_values)
        ),
        "acceptance_fraction": (
            len(accepted_values) / max(1, len(expected_sources))
        ),
        "mean": float(np.mean(values)) if values else None,
        "minimum": float(np.min(values)) if values else None,
        "accepted_mean": (
            float(np.mean(accepted_values))
            if accepted_values
            else None
        ),
        "fraction_at_least_0_80": (
            float(np.mean(np.asarray(values) >= 0.80))
            if values
            else None
        ),
    }


def main() -> int:
    args = build_parser().parse_args()
    collect_results = bool(args.execute or args.summarize_only)
    records = read_manifest(args.manifest)
    if any(record.split == "test" for record in records):
        raise RuntimeError(
            "NIR preprocessing search refuses manifests containing test rows"
        )
    if any("consumed" not in record.dataset for record in records):
        raise RuntimeError(
            "UNN-6 must be explicitly marked consumed development data"
        )
    folds = grouped_folds(records)
    strategies = args.strategy or list(INFRARED_STRATEGIES)
    confidences = args.pose_confidence or [0.20, 0.25]
    image_sizes = args.image_size or [384, 512]
    if any(not 0.0 <= value <= 1.0 for value in confidences):
        raise ValueError("Pose confidence values must be between 0 and 1")
    if any(value <= 0 for value in image_sizes):
        raise ValueError("Image sizes must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = load_config(args.base_config)
    results: list[dict[str, object]] = []
    for strategy in strategies:
        for confidence in confidences:
            for image_size in image_sizes:
                candidate_id = (
                    f"{strategy}_conf{confidence:.2f}_size{image_size}"
                    .replace(".", "p")
                )
                candidate_dir = output_dir / candidate_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                config_path = candidate_dir / "config.yaml"
                config_path.write_text(
                    yaml.safe_dump(
                        _candidate_config(
                            base_config,
                            strategy=strategy,
                            confidence=confidence,
                            image_size=image_size,
                        ),
                        sort_keys=False,
                    ),
                    encoding="utf-8",
                )
                fold_results: list[dict[str, object]] = []
                for fold_id, captures, fold_records in folds:
                    manifest_path = candidate_dir / f"{fold_id}.csv"
                    write_manifest(manifest_path, fold_records)
                    cache_dir = candidate_dir / fold_id
                    rejection_log = candidate_dir / f"{fold_id}_rejections.jsonl"
                    if args.execute:
                        command = [
                            sys.executable,
                            str(PROJECT_ROOT / "tools" / "extract_pose.py"),
                            "--manifest",
                            str(manifest_path),
                            "--output-dir",
                            str(cache_dir),
                            "--config",
                            str(config_path),
                            "--pose-batch-size",
                            str(args.pose_batch_size),
                            "--resume",
                            "--rejection-log",
                            str(rejection_log),
                        ]
                        if args.max_videos is not None:
                            command.extend(
                                ["--max-videos", str(args.max_videos)]
                            )
                        subprocess.run(
                            command,
                            cwd=PROJECT_ROOT,
                            check=True,
                        )
                    fold_results.append(
                        {
                            "fold": fold_id,
                            "validation_captures": list(captures),
                            "coverage": (
                                _coverage(
                                    cache_dir,
                                    {
                                        _source_key(record.video_path)
                                        for record in fold_records
                                    },
                                    rejection_log,
                                )
                                if collect_results
                                else None
                            ),
                        }
                    )
                means = [
                    float(item["coverage"]["mean"])
                    for item in fold_results
                    if item["coverage"]
                    and item["coverage"]["mean"] is not None
                ]
                results.append(
                    {
                        "candidate_id": candidate_id,
                        "strategy": strategy,
                        "pose_confidence": confidence,
                        "image_size": image_size,
                        "folds": fold_results,
                        "mean_coverage": (
                            float(np.mean(means)) if means else None
                        ),
                        "worst_fold_coverage": (
                            float(np.min(means)) if means else None
                        ),
                    }
                )
    if collect_results:
        results.sort(
            key=lambda item: (
                float(item["worst_fold_coverage"] or -1.0),
                float(item["mean_coverage"] or -1.0),
            ),
            reverse=True,
        )
    best_worst_coverage = (
        float(results[0]["worst_fold_coverage"])
        if collect_results
        and results
        and results[0]["worst_fold_coverage"] is not None
        else None
    )
    report = {
        "schema_version": 1,
        "selection_scope": "consumed_unn6_grouped_development_cv",
        "test_split_accessed": False,
        "executed": collect_results,
        "pose_extraction_run_this_invocation": bool(args.execute),
        "coverage_target": 0.80,
        "coverage_policy": (
            "All expected videos count. Low-coverage rejections retain their "
            "measured coverage and no-pose/missing results count as zero."
        ),
        "ranking": "worst_fold_coverage_then_mean",
        "coverage_gate_passed": (
            best_worst_coverage is not None
            and best_worst_coverage >= 0.80
        ),
        "requires_pose_keypoint_calibration": (
            best_worst_coverage is not None
            and best_worst_coverage < 0.80
        ),
        "candidates": results,
    }
    report_path = output_dir / "search_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(report_path.resolve()),
                "executed": collect_results,
                "candidates": len(results),
                "folds": len(folds),
                "best": (
                    results[0]["candidate_id"]
                    if collect_results
                    else None
                ),
                "best_worst_fold_coverage": best_worst_coverage,
                "coverage_gate_passed": report["coverage_gate_passed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
