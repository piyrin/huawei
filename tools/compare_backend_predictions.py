from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load(path: str | Path) -> dict[int, dict[str, Any]]:
    source = Path(path)
    records: dict[int, dict[str, Any]] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            frame_index = int(record["frame_index"])
            if frame_index in records:
                raise ValueError(
                    f"Duplicate frame_index={frame_index} in {source}:{line_number}"
                )
            records[frame_index] = record
    return records


def _compare_pair(
    reference: dict[int, dict[str, Any]],
    candidate: dict[int, dict[str, Any]],
    *,
    minimum_frames: int,
    keypoint_confidence: float,
) -> dict[str, Any]:
    frame_indices = sorted(set(reference) & set(candidate))
    if len(frame_indices) < minimum_frames:
        raise ValueError(
            f"Only {len(frame_indices)} common frames; require {minimum_frames}"
        )
    frame_indices = frame_indices[:minimum_frames]
    label_matches = 0
    label_frames = 0
    keypoint_errors: list[float] = []
    reference_valid = 0
    candidate_valid = 0

    for frame_index in frame_indices:
        left = reference[frame_index]
        right = candidate[frame_index]
        left_valid = bool(left.get("pose_valid", False))
        right_valid = bool(right.get("pose_valid", False))
        reference_valid += int(left_valid)
        candidate_valid += int(right_valid)

        left_label = left.get("label")
        right_label = right.get("label")
        if left_label is not None or right_label is not None:
            label_frames += 1
            label_matches += int(left_label == right_label)

        if not left_valid or not right_valid:
            continue
        left_points = np.asarray(left.get("keypoints", []), dtype=np.float32)
        right_points = np.asarray(right.get("keypoints", []), dtype=np.float32)
        count = min(len(left_points), len(right_points), 17)
        if count == 0:
            continue
        left_points = left_points[:count]
        right_points = right_points[:count]
        visible = (
            (left_points[:, 2] >= keypoint_confidence)
            & (right_points[:, 2] >= keypoint_confidence)
        )
        if not np.any(visible):
            continue
        width = max(1, int(left.get("width", right.get("width", 1))))
        height = max(1, int(left.get("height", right.get("height", 1))))
        diagonal = float(np.hypot(width, height))
        errors = np.linalg.norm(
            left_points[visible, :2] - right_points[visible, :2],
            axis=1,
        )
        keypoint_errors.extend((errors / diagonal).tolist())

    agreement = (
        float(label_matches / label_frames) if label_frames else 0.0
    )
    median_error = (
        float(np.median(keypoint_errors)) if keypoint_errors else float("inf")
    )
    reference_coverage = reference_valid / len(frame_indices)
    candidate_coverage = candidate_valid / len(frame_indices)
    coverage_difference = abs(reference_coverage - candidate_coverage)
    return {
        "frames": len(frame_indices),
        "label_frames": label_frames,
        "downstream_agreement": agreement,
        "visible_keypoints_compared": len(keypoint_errors),
        "keypoint_median_error_diagonal_ratio": median_error,
        "reference_pose_coverage": reference_coverage,
        "candidate_pose_coverage": candidate_coverage,
        "pose_coverage_difference": coverage_difference,
        "gates": {
            "downstream_agreement_ge_95pct": agreement >= 0.95,
            "keypoint_median_error_le_2pct": median_error <= 0.02,
            "pose_coverage_difference_le_5pct": coverage_difference <= 0.05,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare PyTorch, ONNX and RKNN prediction snapshots."
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--rknn", required=True)
    parser.add_argument("--minimum-frames", type=int, default=100)
    parser.add_argument("--keypoint-confidence", type=float, default=0.25)
    parser.add_argument(
        "--output", default="outputs/formal/backend_consistency.json"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    reference = _load(args.reference)
    pairs = {
        "onnx": _compare_pair(
            reference,
            _load(args.onnx),
            minimum_frames=args.minimum_frames,
            keypoint_confidence=args.keypoint_confidence,
        ),
        "rknn": _compare_pair(
            reference,
            _load(args.rknn),
            minimum_frames=args.minimum_frames,
            keypoint_confidence=args.keypoint_confidence,
        ),
    }
    gate_names = (
        "downstream_agreement_ge_95pct",
        "keypoint_median_error_le_2pct",
        "pose_coverage_difference_le_5pct",
    )
    gates = {
        name: all(pair["gates"][name] for pair in pairs.values())
        for name in gate_names
    }
    report = {
        "schema_version": 1,
        "reference": args.reference,
        "candidates": pairs,
        "gates": gates,
        "passed": all(gates.values()),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(gates, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
