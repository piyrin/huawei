from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.alarm import FallStateMachine
from fall_detector.metrics import (
    binary_metrics,
    classification_report,
    event_metrics,
)
from fall_detector.schemas import PoseFeature, TemporalPrediction
from fall_detector.temporal import RuleTemporalModel
from fall_detector.temporal.tcn import LightweightTCN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate sequence and event-level fall performance."
    )
    parser.add_argument("--dataset", default="data/features/sequences.npz")
    parser.add_argument("--checkpoint", default="models/temporal/tcn.pt")
    parser.add_argument("--baseline-checkpoint")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="outputs/tcn_metrics.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--minimum-fall-recall", type=float, default=0.90)
    parser.add_argument(
        "--minimum-threshold",
        type=float,
        default=0.10,
        help="Lowest fall probability considered during calibration",
    )
    parser.add_argument("--event-gap", type=float, default=1.0)
    parser.add_argument("--match-tolerance", type=float, default=1.0)
    return parser


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _load_checkpoint_predictions(
    checkpoint_path: str | Path,
    features: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, list[str], dict[str, object]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    labels = list(checkpoint["labels"])
    settings = checkpoint["model_config"]
    model = LightweightTCN(
        input_features=int(settings["input_features"]),
        channels=int(settings["channels"]),
        classes=len(labels),
        dropout=float(settings["dropout"]),
        pooling=str(settings.get("pooling", "mean")),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    values = (features - mean) / np.maximum(std, 1e-6)
    probabilities: list[np.ndarray] = []
    batch_size = 1024
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(
                device
            )
            probabilities.append(
                torch.softmax(model(batch), dim=1).cpu().numpy()
            )
    return np.concatenate(probabilities), labels, checkpoint


def _tune_threshold(
    probabilities: np.ndarray,
    targets: np.ndarray,
    minimum_recall: float,
    minimum_threshold: float,
) -> dict[str, object]:
    best: tuple[tuple[float, float, float], float, dict[str, float | int]] | None = (
        None
    )
    for threshold in np.linspace(minimum_threshold, 0.90, 89):
        metrics = binary_metrics(targets, probabilities >= threshold)
        recall = float(metrics["recall"])
        f1 = float(metrics["f1"])
        precision = float(metrics["precision"])
        score = (
            1.0 if recall >= minimum_recall else 0.0,
            f1 if recall >= minimum_recall else recall,
            precision,
        )
        if best is None or score > best[0]:
            best = (score, float(threshold), metrics)
    assert best is not None
    return {
        "threshold": best[1],
        "metrics": best[2],
        "minimum_recall": minimum_recall,
        "recall_constraint_met": float(best[2]["recall"]) >= minimum_recall,
    }


def _state_machine_flags(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
    sources: np.ndarray,
    timestamps: np.ndarray,
    is_lying: np.ndarray,
    settings: dict[str, float | int],
) -> np.ndarray:
    output = np.zeros((len(probabilities),), dtype=bool)
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, source in enumerate(sources):
        grouped[str(source)].append(index)
    for indices in grouped.values():
        machine = FallStateMachine(
            suspect_threshold=float(settings["suspect_threshold"]),
            confirm_threshold=float(settings["confirm_threshold"]),
            reset_threshold=float(settings["reset_threshold"]),
            confirm_frames=int(settings["confirm_frames"]),
            reset_frames=int(settings["reset_frames"]),
            lying_seconds=float(settings["lying_seconds"]),
            recovery_frames=int(settings["recovery_frames"]),
            recovery_seconds=float(settings["recovery_seconds"]),
        )
        for index in sorted(indices, key=lambda item: float(timestamps[item])):
            prediction = TemporalPrediction(
                label=labels[int(predictions[index])],
                fall_probability=float(probabilities[index]),
            )
            decision = machine.update(
                track_id=1,
                prediction=prediction,
                is_lying=bool(is_lying[index]),
                timestamp=float(timestamps[index]),
            )
            output[index] = decision.state.value == "confirmed"
    return output


def _tune_state_machine(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
    sources: np.ndarray,
    timestamps: np.ndarray,
    is_lying: np.ndarray,
    targets: np.ndarray,
    *,
    minimum_recall: float,
    minimum_threshold: float,
    event_gap: float,
    match_tolerance: float,
) -> dict[str, object]:
    best: tuple[tuple[float, ...], dict[str, float | int], dict[str, object]] | None = None
    threshold_values = np.unique(
        np.concatenate(
            [
                np.asarray([minimum_threshold], dtype=np.float64),
                np.linspace(max(0.05, minimum_threshold), 0.85, 17),
            ]
        )
    )
    for threshold in threshold_values:
        for confirm_frames in (1, 2, 3):
            for lying_seconds in (0.0, 0.4, 0.8):
                settings: dict[str, float | int] = {
                    "suspect_threshold": max(
                        minimum_threshold,
                        float(threshold) - 0.15,
                    ),
                    "confirm_threshold": float(threshold),
                    "reset_threshold": max(
                        max(0.01, min(0.05, minimum_threshold / 2.0)),
                        float(threshold) - 0.35,
                    ),
                    "confirm_frames": confirm_frames,
                    "reset_frames": 3,
                    "lying_seconds": lying_seconds,
                    "recovery_frames": 3,
                    "recovery_seconds": 1.0,
                }
                flags = _state_machine_flags(
                    probabilities,
                    predictions,
                    labels,
                    sources,
                    timestamps,
                    is_lying,
                    settings,
                )
                metrics = event_metrics(
                    sources,
                    timestamps,
                    targets,
                    flags,
                    max_gap=event_gap,
                    match_tolerance=match_tolerance,
                )
                recall = float(metrics["recall"])
                f1 = float(metrics["f1"])
                false_alarms = float(metrics["false_alarms_per_hour"])
                delay = metrics["mean_alarm_delay_s"]
                delay_value = float(delay) if delay is not None else float("inf")
                if recall >= minimum_recall:
                    score = (1.0, -false_alarms, f1, -delay_value)
                else:
                    score = (0.0, recall, f1, -false_alarms, -delay_value)
                if best is None or score > best[0]:
                    best = (score, settings, metrics)
    assert best is not None
    return {
        "settings": best[1],
        "validation_events": best[2],
        "minimum_recall": minimum_recall,
        "recall_constraint_met": (
            float(best[2]["recall"]) >= minimum_recall
        ),
    }


def _pose_feature(vector: np.ndarray, timestamp: float) -> PoseFeature:
    extras = vector[51:60]
    return PoseFeature(
        track_id=1,
        vector=vector.astype(np.float32, copy=False),
        timestamp=float(timestamp),
        metrics={
            "aspect_ratio": float(extras[0]),
            "center_y": float(extras[1]),
            "vertical_velocity": float(extras[2]),
            "height_change_rate": float(extras[3]),
            "torso_angle": float(extras[4] * 90.0),
            "torso_velocity": float(extras[5] * 180.0),
            "visible_ratio": float(extras[6]),
            "is_lying": float(extras[7]),
            "low_position": float(extras[8]),
        },
    )


def _rule_probabilities(
    features: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
) -> np.ndarray:
    model = RuleTemporalModel(minimum_frames=8)
    values = np.zeros((len(features),), dtype=np.float32)
    for index, window in enumerate(features):
        timestamps = np.linspace(
            float(start_times[index]),
            float(end_times[index]),
            len(window),
        )
        sequence = [
            _pose_feature(vector, timestamp)
            for vector, timestamp in zip(window, timestamps, strict=True)
        ]
        values[index] = model.predict(sequence).fall_probability
    return values


def _subset_report(
    targets: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
    selectors: np.ndarray,
    group_values: np.ndarray,
) -> dict[str, object]:
    report: dict[str, object] = {}
    for value in sorted(set(group_values[selectors].tolist())):
        indices = selectors & (group_values == value)
        if not np.any(indices):
            continue
        report[str(value)] = classification_report(
            targets[indices],
            predictions[indices],
            labels,
        )
    return report


def _event_subset_report(
    sources: np.ndarray,
    timestamps: np.ndarray,
    targets: np.ndarray,
    rule_flags: np.ndarray,
    tcn_flags: np.ndarray,
    state_flags: np.ndarray,
    selectors: np.ndarray,
    group_values: np.ndarray,
    *,
    event_gap: float,
    match_tolerance: float,
) -> dict[str, object]:
    report: dict[str, object] = {}
    for value in sorted(set(group_values[selectors].tolist())):
        indices = selectors & (group_values == value)
        if not np.any(indices):
            continue
        report[str(value)] = {
            "rule": event_metrics(
                sources[indices],
                timestamps[indices],
                targets[indices],
                rule_flags[indices],
                max_gap=event_gap,
                match_tolerance=match_tolerance,
            ),
            "tcn": event_metrics(
                sources[indices],
                timestamps[indices],
                targets[indices],
                tcn_flags[indices],
                max_gap=event_gap,
                match_tolerance=match_tolerance,
            ),
            "tcn_state_machine": event_metrics(
                sources[indices],
                timestamps[indices],
                targets[indices],
                state_flags[indices],
                max_gap=event_gap,
                match_tolerance=match_tolerance,
            ),
        }
    return report


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 < args.minimum_threshold < 0.90:
        raise ValueError("minimum-threshold must be between 0 and 0.90")
    device = _resolve_device(args.device)
    with np.load(args.dataset, allow_pickle=False) as payload:
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = np.char.lower(payload["splits"].astype(str))
        sources = payload["sources"].astype(str)
        datasets = payload["datasets"].astype(str)
        modalities = payload["modalities"].astype(str)
        variants = payload["variants"].astype(str)
        start_times = payload["start_times"].astype(np.float32)
        end_times = payload["end_times"].astype(np.float32)
        is_augmented = payload["is_augmented"].astype(bool)
        feature_augmented = (
            payload["feature_augmented"].astype(bool)
            if "feature_augmented" in payload
            else np.zeros((len(features),), dtype=bool)
        )

    all_probabilities, labels, checkpoint = _load_checkpoint_predictions(
        args.checkpoint,
        features,
        device,
    )
    label_to_index = {label: index for index, label in enumerate(labels)}
    unknown = sorted(set(text_labels) - set(labels))
    if unknown:
        raise RuntimeError(f"Checkpoint does not contain labels: {unknown}")
    targets = np.asarray(
        [label_to_index[label] for label in text_labels],
        dtype=np.int64,
    )
    fall_index = label_to_index["fall"]

    validation_selector = (
        (splits == "val")
        & (variants == "original")
        & ~feature_augmented
    )
    if not np.any(validation_selector):
        validation_selector = (splits == "val") & ~feature_augmented
    tuning = _tune_threshold(
        all_probabilities[validation_selector, fall_index],
        targets[validation_selector] == fall_index,
        args.minimum_fall_recall,
        args.minimum_threshold,
    )
    threshold = float(tuning["threshold"])

    requested_split_selector = (
        (splits == args.split.lower())
        & (variants == "original")
        & ~feature_augmented
    )
    primary_dataset_mask = np.char.startswith(
        np.char.lower(datasets),
        "omnifall",
    )
    if not np.any(requested_split_selector & primary_dataset_mask):
        primary_dataset_mask = np.ones((len(datasets),), dtype=bool)
    selector = requested_split_selector & primary_dataset_mask
    evaluated_split = args.split.lower()
    if not np.any(selector) and evaluated_split == "test":
        selector = validation_selector
        evaluated_split = "val"
    if not np.any(selector):
        raise RuntimeError(f"No unaugmented samples for split: {args.split}")

    class_predictions = all_probabilities.argmax(axis=1)
    fall_probabilities = all_probabilities[:, fall_index]
    tcn_flags = fall_probabilities >= threshold
    lying_flags = features[:, -1, 58] >= 0.5
    truth_flags = targets == fall_index
    state_tuning = _tune_state_machine(
        fall_probabilities[validation_selector],
        class_predictions[validation_selector],
        labels,
        sources[validation_selector],
        end_times[validation_selector],
        lying_flags[validation_selector],
        truth_flags[validation_selector],
        minimum_recall=args.minimum_fall_recall,
        minimum_threshold=args.minimum_threshold,
        event_gap=args.event_gap,
        match_tolerance=args.match_tolerance,
    )
    state_flags = _state_machine_flags(
        fall_probabilities,
        class_predictions,
        labels,
        sources,
        end_times,
        lying_flags,
        state_tuning["settings"],
    )
    evaluation_selector = (
        (splits == evaluated_split)
        & ~feature_augmented
    )
    primary_evaluation_selector = (
        evaluation_selector & primary_dataset_mask
    )
    rule_flags_all = np.zeros((len(features),), dtype=bool)
    rule_flags_all[evaluation_selector] = (
        _rule_probabilities(
            features[evaluation_selector],
            start_times[evaluation_selector],
            end_times[evaluation_selector],
        )
        >= 0.68
    )
    rule_flags = rule_flags_all[selector]

    selected_sources = sources[selector]
    selected_times = end_times[selector]
    report: dict[str, object] = {
        "requested_split": args.split,
        "evaluated_split": evaluated_split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": str(device),
        "threshold_tuning": tuning,
        "state_machine_tuning": state_tuning,
        "classification": classification_report(
            targets[selector],
            class_predictions[selector],
            labels,
        ),
        "fall_binary": binary_metrics(
            truth_flags[selector],
            tcn_flags[selector],
        ),
        "events": {
            "rule": event_metrics(
                selected_sources,
                selected_times,
                truth_flags[selector],
                rule_flags,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "tcn": event_metrics(
                selected_sources,
                selected_times,
                truth_flags[selector],
                tcn_flags[selector],
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "tcn_state_machine": event_metrics(
                selected_sources,
                selected_times,
                truth_flags[selector],
                state_flags[selector],
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
        },
        "stratified": {
            "dataset": _subset_report(
                targets,
                class_predictions,
                labels,
                (splits == evaluated_split) & ~feature_augmented,
                datasets,
            ),
            "modality": _subset_report(
                targets,
                class_predictions,
                labels,
                (splits == evaluated_split) & ~feature_augmented,
                modalities,
            ),
            "variant": _subset_report(
                targets,
                class_predictions,
                labels,
                primary_evaluation_selector,
                variants,
            ),
        },
        "event_stratified": {
            "dataset": _event_subset_report(
                sources,
                end_times,
                truth_flags,
                rule_flags_all,
                tcn_flags,
                state_flags,
                evaluation_selector,
                datasets,
                event_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "modality": _event_subset_report(
                sources,
                end_times,
                truth_flags,
                rule_flags_all,
                tcn_flags,
                state_flags,
                evaluation_selector,
                modalities,
                event_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "variant": _event_subset_report(
                sources,
                end_times,
                truth_flags,
                rule_flags_all,
                tcn_flags,
                state_flags,
                primary_evaluation_selector,
                variants,
                event_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
        },
        "model": {
            "parameters": int(
                sum(
                    tensor.numel()
                    for tensor in checkpoint["state_dict"].values()
                )
            ),
            "checkpoint_bytes": Path(args.checkpoint).stat().st_size,
            "config": checkpoint["model_config"],
        },
    }

    if args.baseline_checkpoint:
        baseline_probabilities, baseline_labels, _ = (
            _load_checkpoint_predictions(
                args.baseline_checkpoint,
                features,
                device,
            )
        )
        if baseline_labels != labels:
            raise RuntimeError("Baseline and augmented checkpoints differ in labels")
        baseline_tuning = _tune_threshold(
            baseline_probabilities[validation_selector, fall_index],
            targets[validation_selector] == fall_index,
            args.minimum_fall_recall,
            args.minimum_threshold,
        )
        baseline_threshold = float(baseline_tuning["threshold"])
        baseline_predictions = baseline_probabilities.argmax(axis=1)
        baseline_fall = (
            baseline_probabilities[:, fall_index] >= baseline_threshold
        )
        baseline_state_tuning = _tune_state_machine(
            baseline_probabilities[validation_selector, fall_index],
            baseline_predictions[validation_selector],
            labels,
            sources[validation_selector],
            end_times[validation_selector],
            lying_flags[validation_selector],
            truth_flags[validation_selector],
            minimum_recall=args.minimum_fall_recall,
            minimum_threshold=args.minimum_threshold,
            event_gap=args.event_gap,
            match_tolerance=args.match_tolerance,
        )
        baseline_state = _state_machine_flags(
            baseline_probabilities[:, fall_index],
            baseline_predictions,
            labels,
            sources,
            end_times,
            lying_flags,
            baseline_state_tuning["settings"],
        )
        report["ablation"] = {
            "baseline_threshold_tuning": baseline_tuning,
            "baseline_state_machine_tuning": baseline_state_tuning,
            "rule": report["events"]["rule"],
            "tcn_without_augmentation": classification_report(
                targets[selector],
                baseline_predictions[selector],
                labels,
            ),
            "tcn_without_augmentation_events": event_metrics(
                selected_sources,
                selected_times,
                truth_flags[selector],
                baseline_fall[selector],
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "tcn_state_machine_without_augmentation_events": event_metrics(
                selected_sources,
                selected_times,
                truth_flags[selector],
                baseline_state[selector],
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
            ),
            "tcn_with_augmentation": report["classification"],
            "tcn_with_augmentation_state_machine_events": report["events"][
                "tcn_state_machine"
            ],
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Metrics written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
