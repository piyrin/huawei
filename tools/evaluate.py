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
    event_metrics_from_intervals,
)
from fall_detector.schemas import PoseFeature, TemporalPrediction
from fall_detector.temporal import RuleTemporalModel
from fall_detector.temporal.tcn import (
    LightweightTCN,
    MultiTaskTCN,
    MultiTaskTCNV3,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate sequence and event-level fall performance."
    )
    parser.add_argument("--dataset", default="data/features/sequences.npz")
    parser.add_argument("--checkpoint", default="models/temporal/tcn.pt")
    parser.add_argument("--baseline-checkpoint")
    parser.add_argument(
        "--frozen-tuning-from",
        help=(
            "Metrics JSON containing validation-derived threshold_tuning and "
            "state_machine_tuning. Required for a test-only external dataset "
            "so no test label is used for calibration."
        ),
    )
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
    parser.add_argument(
        "--allow-legacy-endpoint-events",
        action="store_true",
        help="Explicitly evaluate a schema-v1 endpoint-label artifact.",
    )
    parser.add_argument(
        "--allow-failed-calibration",
        action="store_true",
        help=(
            "Allow a validation calibration whose action/event gates failed. "
            "Diagnostic only; never use this for formal candidate promotion."
        ),
    )
    return parser


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _load_checkpoint_predictions(
    checkpoint_path: str | Path,
    features: np.ndarray,
    device: torch.device,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    dict[str, object],
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    labels = list(checkpoint["labels"])
    settings = checkpoint["model_config"]
    architecture = str(
        settings.get(
            "architecture",
            checkpoint.get("checkpoint_schema", "single_task"),
        )
    )
    multitask = architecture in {
        "multitask_tcn",
        "multitask_tcn_v2",
        "multitask_tcn_v3",
    }
    multitask_v3 = architecture == "multitask_tcn_v3"
    if multitask_v3:
        model = MultiTaskTCNV3(
            input_features=int(settings["input_features"]),
            channels=int(settings["channels"]),
            classes=len(labels),
            dropout=float(settings["dropout"]),
            recent_frames=int(settings.get("recent_frames", 8)),
        )
    else:
        model_type = MultiTaskTCN if multitask else LightweightTCN
        model = model_type(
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
    event_probabilities: list[np.ndarray] = []
    lying_probabilities: list[np.ndarray] = []
    bend_probabilities: list[np.ndarray] = []
    batch_size = 1024
    fall_index = labels.index("fall")
    lie_index = labels.index("lie") if "lie" in labels else None
    fallen_index = labels.index("fallen") if "fallen" in labels else None
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(
                device
            )
            outputs = model(batch)
            if multitask_v3:
                (
                    action_logits,
                    event_logits,
                    landing_logits,
                    bend_logits,
                ) = outputs
                action = torch.softmax(action_logits, dim=1)
                event = torch.sigmoid(event_logits)
                lying = torch.sigmoid(landing_logits)
                bend = torch.sigmoid(bend_logits)
            elif multitask:
                action_logits, event_logits, lying_logits = outputs
                action = torch.softmax(action_logits, dim=1)
                event = torch.sigmoid(event_logits)
                lying = torch.sigmoid(lying_logits)
                bend = (
                    action[:, labels.index("bend")]
                    if "bend" in labels
                    else torch.zeros_like(event)
                )
            else:
                action = torch.softmax(outputs, dim=1)
                event = action[:, fall_index]
                lying = torch.zeros_like(event)
                if lie_index is not None:
                    lying = lying + action[:, lie_index]
                if fallen_index is not None:
                    lying = lying + action[:, fallen_index]
                lying = lying.clamp(max=1.0)
                bend = (
                    action[:, labels.index("bend")]
                    if "bend" in labels
                    else torch.zeros_like(event)
                )
            probabilities.append(action.cpu().numpy())
            event_probabilities.append(event.cpu().numpy())
            lying_probabilities.append(lying.cpu().numpy())
            bend_probabilities.append(bend.cpu().numpy())
    return (
        np.concatenate(probabilities),
        np.concatenate(event_probabilities),
        np.concatenate(lying_probabilities),
        np.concatenate(bend_probabilities),
        labels,
        checkpoint,
    )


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
    *,
    action_probabilities: np.ndarray | None = None,
    landing_probabilities: np.ndarray | None = None,
    bend_probabilities: np.ndarray | None = None,
    rule_probabilities: np.ndarray | None = None,
    dynamic_probabilities: np.ndarray | None = None,
    pose_reliability: np.ndarray | None = None,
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
            lying_probability_threshold=float(
                settings.get("lying_probability_threshold", 0.5)
            ),
            landing_probability_threshold=float(
                settings.get("landing_probability_threshold", 0.5)
            ),
            confirmation_timeout=float(
                settings.get("confirmation_timeout", 1.5)
            ),
            adl_veto_threshold=float(
                settings.get("adl_veto_threshold", 0.75)
            ),
            high_confidence_threshold=float(
                settings.get("high_confidence_threshold", 0.92)
            ),
            rule_rescue_threshold=float(
                settings.get("rule_rescue_threshold", 0.78)
            ),
            dynamic_rescue_threshold=float(
                settings.get("dynamic_rescue_threshold", 0.72)
            ),
            rule_rescue_frames=int(
                settings.get("rule_rescue_frames", 2)
            ),
            low_reliability_threshold=float(
                settings.get("low_reliability_threshold", 0.45)
            ),
            low_reliability_confirm_frames=int(
                settings.get("low_reliability_confirm_frames", 2)
            ),
            recovery_frames=int(settings["recovery_frames"]),
            recovery_seconds=float(settings["recovery_seconds"]),
        )
        for index in sorted(indices, key=lambda item: float(timestamps[item])):
            details = {
                "event_probability": float(probabilities[index]),
                "landing_probability": float(
                    landing_probabilities[index]
                    if landing_probabilities is not None
                    else is_lying[index]
                ),
                "rule_probability": float(
                    rule_probabilities[index]
                    if rule_probabilities is not None
                    else 0.0
                ),
                "dynamic_probability": float(
                    dynamic_probabilities[index]
                    if dynamic_probabilities is not None
                    else 0.0
                ),
                "pose_reliability": float(
                    pose_reliability[index]
                    if pose_reliability is not None
                    else 1.0
                ),
            }
            if action_probabilities is not None:
                details.update(
                    {
                        label: float(action_probabilities[index, position])
                        for position, label in enumerate(labels)
                    }
                )
            if bend_probabilities is not None:
                details["bend_probability"] = float(
                    bend_probabilities[index]
                )
            prediction = TemporalPrediction(
                label=labels[int(predictions[index])],
                fall_probability=float(probabilities[index]),
                details=details,
            )
            decision = machine.update(
                track_id=1,
                prediction=prediction,
                is_lying=bool(is_lying[index]),
                timestamp=float(timestamps[index]),
            )
            output[index] = decision.state.value == "confirmed"
    return output


def _window_evidence(
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    extras = np.asarray(features[:, :, 51:60], dtype=np.float32)
    vertical = extras[:, :, 2]
    torso_velocity = np.abs(extras[:, :, 5] * 180.0)
    center = extras[:, :, 1]
    visible = extras[:, :, 6]
    drop = np.clip((vertical.max(axis=1) - 0.08) / 0.37, 0.0, 1.0)
    rotation = np.clip(
        (torso_velocity.max(axis=1) - 20.0) / 120.0,
        0.0,
        1.0,
    )
    center_change = np.clip(
        (center.max(axis=1) - center.min(axis=1) - 0.06) / 0.29,
        0.0,
        1.0,
    )
    dynamic = np.clip(
        0.50 * drop + 0.30 * rotation + 0.20 * center_change,
        0.0,
        1.0,
    )
    recent = extras[:, -min(6, extras.shape[1]) :, :]
    rule = np.clip(
        0.42 * drop
        + 0.23 * rotation
        + 0.20 * center_change
        + 0.10 * recent[:, :, 7].mean(axis=1)
        + 0.05 * recent[:, :, 8].mean(axis=1),
        0.0,
        1.0,
    )
    return rule, dynamic, visible.mean(axis=1)


def _tune_state_machine(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    labels: list[str],
    sources: np.ndarray,
    timestamps: np.ndarray,
    is_lying: np.ndarray,
    targets: np.ndarray,
    action_probabilities: np.ndarray | None = None,
    landing_probabilities: np.ndarray | None = None,
    bend_probabilities: np.ndarray | None = None,
    rule_probabilities: np.ndarray | None = None,
    dynamic_probabilities: np.ndarray | None = None,
    pose_reliability: np.ndarray | None = None,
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
            for lying_seconds in (0.4, 0.8):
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
                    "lying_probability_threshold": 0.5,
                    "confirmation_timeout": 1.5,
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
                        action_probabilities=action_probabilities,
                        landing_probabilities=landing_probabilities,
                        bend_probabilities=bend_probabilities,
                    rule_probabilities=rule_probabilities,
                    dynamic_probabilities=dynamic_probabilities,
                    pose_reliability=pose_reliability,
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
    protocol_metadata: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    report: dict[str, object] = {}
    for value in sorted(set(group_values[selectors].tolist())):
        indices = selectors & (group_values == value)
        if not np.any(indices):
            continue
        report[str(value)] = {
            "rule": _event_report(
                sources,
                timestamps,
                targets,
                rule_flags,
                indices,
                max_gap=event_gap,
                match_tolerance=match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
            "tcn": _event_report(
                sources,
                timestamps,
                targets,
                tcn_flags,
                indices,
                max_gap=event_gap,
                match_tolerance=match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
            "tcn_state_machine": _event_report(
                sources,
                timestamps,
                targets,
                state_flags,
                indices,
                max_gap=event_gap,
                match_tolerance=match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
        }
    return report


def _pose_coverage_report(
    values: np.ndarray | None,
    selector: np.ndarray,
    modalities: np.ndarray,
) -> dict[str, object]:
    if values is None:
        return {
            "available": False,
            "note": "Rebuild the sequence artifact with schema-v2 coverage fields.",
        }
    selected = np.asarray(values[selector], dtype=float)
    by_modality: dict[str, object] = {}
    for modality in sorted(set(modalities[selector].tolist())):
        local = selected[modalities[selector] == modality]
        by_modality[str(modality)] = {
            "mean": float(np.mean(local)),
            "minimum": float(np.min(local)),
            "fraction_at_least_0_80": float(np.mean(local >= 0.80)),
            "windows": int(len(local)),
        }
    return {
        "available": True,
        "mean": float(np.mean(selected)),
        "minimum": float(np.min(selected)),
        "fraction_at_least_0_80": float(np.mean(selected >= 0.80)),
        "windows": int(len(selected)),
        "by_modality": by_modality,
    }


def _worst_domain_report(
    domains: dict[str, object],
) -> dict[str, object]:
    rows = {
        domain: payload["tcn_state_machine"]
        for domain, payload in domains.items()
        if "tcn_state_machine" in payload
    }
    if not rows:
        return {}

    def pick(metric: str, *, maximum: bool = False) -> dict[str, object]:
        domain, values = (
            max if maximum else min
        )(
            rows.items(),
            key=lambda item: float(item[1].get(metric, 0.0)),
        )
        return {
            "domain": domain,
            "value": float(values.get(metric, 0.0)),
        }

    return {
        "lowest_precision": pick("precision"),
        "lowest_recall": pick("recall"),
        "lowest_f1": pick("f1"),
        "highest_false_alarms_per_hour": pick(
            "false_alarms_per_hour",
            maximum=True,
        ),
    }


def _event_report(
    sources: np.ndarray,
    timestamps: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    selector: np.ndarray,
    *,
    max_gap: float,
    match_tolerance: float,
    protocol_metadata: dict[str, np.ndarray] | None,
) -> dict[str, object]:
    if protocol_metadata is not None:
        return event_metrics_from_intervals(
            sources[selector],
            timestamps[selector],
            predictions[selector],
            event_sources=protocol_metadata["event_sources"],
            event_start_times=protocol_metadata["event_start_times"],
            event_end_times=protocol_metadata["event_end_times"],
            event_observable=protocol_metadata["event_observable"],
            source_ids=protocol_metadata["source_ids"],
            source_durations=protocol_metadata["source_durations"],
            max_gap=max_gap,
            match_tolerance=match_tolerance,
        )
    return event_metrics(
        sources[selector],
        timestamps[selector],
        targets[selector],
        predictions[selector],
        max_gap=max_gap,
        match_tolerance=match_tolerance,
    )


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 < args.minimum_threshold < 0.90:
        raise ValueError("minimum-threshold must be between 0 and 0.90")
    device = _resolve_device(args.device)
    with np.load(args.dataset, allow_pickle=False) as payload:
        sequence_schema_version = (
            int(payload["schema_version"].item())
            if "schema_version" in payload
            else 1
        )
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
        window_pose_coverage = (
            payload["window_pose_coverage"].astype(np.float32)
            if "window_pose_coverage" in payload
            else None
        )
        if sequence_schema_version >= 2:
            event_targets_from_protocol = payload["event_targets"].astype(
                bool
            )
            landing_targets_from_protocol = payload[
                "landing_targets"
            ].astype(bool)
            protocol_metadata: dict[str, np.ndarray] | None = {
                "event_sources": payload["event_sources"].astype(str),
                "event_start_times": payload["event_start_times"].astype(
                    np.float32
                ),
                "event_end_times": payload["event_end_times"].astype(
                    np.float32
                ),
                "event_observable": payload["event_observable"].astype(bool),
                "source_ids": payload["source_ids"].astype(str),
                "source_durations": payload["source_durations"].astype(
                    np.float32
                ),
            }
        elif args.allow_legacy_endpoint_events:
            event_targets_from_protocol = np.zeros(
                (len(features),),
                dtype=bool,
            )
            landing_targets_from_protocol = np.zeros(
                (len(features),),
                dtype=bool,
            )
            protocol_metadata = None
        else:
            raise RuntimeError(
                "Sequence schema v2 is required. Pass "
                "--allow-legacy-endpoint-events only for historical reports."
            )

    (
        all_probabilities,
        fall_probabilities,
        predicted_lying_probabilities,
        predicted_bend_probabilities,
        labels,
        checkpoint,
    ) = _load_checkpoint_predictions(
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
    frozen_tuning: dict[str, object] | None = None
    if args.frozen_tuning_from:
        frozen_path = Path(args.frozen_tuning_from)
        frozen_tuning = json.loads(frozen_path.read_text(encoding="utf-8"))
        if "profiles" in frozen_tuning:
            calibration_checkpoint = Path(
                str(frozen_tuning.get("checkpoint", ""))
            ).resolve()
            if calibration_checkpoint != Path(args.checkpoint).resolve():
                raise RuntimeError(
                    "Frozen calibration belongs to a different checkpoint"
                )
            calibration_selector = (
                (splits == args.split.lower())
                & (variants == "original")
                & ~feature_augmented
            )
            if not np.any(calibration_selector) and args.split == "test":
                calibration_selector = validation_selector
            calibration_modalities = sorted(
                set(modalities[calibration_selector].tolist())
            )
            if len(calibration_modalities) != 1:
                raise RuntimeError(
                    "A frozen modality profile requires exactly one modality"
                )
            calibration_modality = calibration_modalities[0]
            profile = frozen_tuning["profiles"].get(calibration_modality)
            if not profile:
                raise RuntimeError(
                    "Frozen calibration has no profile for "
                    f"{calibration_modality}"
                )
            if (
                profile.get("all_gates_passed") is not True
                and not args.allow_failed_calibration
            ):
                raise RuntimeError(
                    "Frozen validation calibration failed hard gates"
                )
            tuning = {
                "threshold": float(
                    profile["settings"]["confirm_threshold"]
                ),
                "source": "joint_validation_calibrator",
                "modality": calibration_modality,
            }
            frozen_tuning = {
                **frozen_tuning,
                "threshold_tuning": tuning,
                "state_machine_tuning": {
                    "settings": profile["settings"],
                    "validation_events": profile["validation_events"],
                },
            }
        else:
            if "threshold_tuning" not in frozen_tuning:
                raise RuntimeError(
                    "Frozen metrics do not contain threshold_tuning"
                )
            if "state_machine_tuning" not in frozen_tuning:
                raise RuntimeError(
                    "Frozen metrics do not contain state_machine_tuning"
                )
            tuning = frozen_tuning["threshold_tuning"]
    else:
        if not np.any(validation_selector):
            raise RuntimeError(
                "No validation samples available for calibration. "
                "Use --frozen-tuning-from with validation-derived settings."
            )
        tuning = _tune_threshold(
            fall_probabilities[validation_selector],
            (
                event_targets_from_protocol[validation_selector]
                if sequence_schema_version >= 2
                else targets[validation_selector] == fall_index
            ),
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
    selector = requested_split_selector
    evaluated_split = args.split.lower()
    if not np.any(selector) and evaluated_split == "test":
        selector = validation_selector
        evaluated_split = "val"
    if not np.any(selector):
        raise RuntimeError(f"No unaugmented samples for split: {args.split}")

    class_predictions = all_probabilities.argmax(axis=1)
    tcn_flags = fall_probabilities >= threshold
    feature_lying_flags = features[:, -1, 58] >= 0.5
    lying_flags = feature_lying_flags | (
        predicted_lying_probabilities >= 0.5
    )
    rule_evidence, dynamic_evidence, pose_reliability = _window_evidence(
        features
    )
    truth_flags = (
        event_targets_from_protocol
        if sequence_schema_version >= 2
        else targets == fall_index
    )
    lying_truth = (
        landing_targets_from_protocol
        if sequence_schema_version >= 2
        else np.isin(text_labels, np.asarray(["lie", "fallen"]))
    )
    if frozen_tuning is not None:
        state_tuning = frozen_tuning["state_machine_tuning"]
    else:
        state_tuning = _tune_state_machine(
            fall_probabilities[validation_selector],
            class_predictions[validation_selector],
            labels,
            sources[validation_selector],
            end_times[validation_selector],
            lying_flags[validation_selector],
            truth_flags[validation_selector],
            action_probabilities=all_probabilities[validation_selector],
            landing_probabilities=predicted_lying_probabilities[
                validation_selector
            ],
            bend_probabilities=predicted_bend_probabilities[
                validation_selector
            ],
            rule_probabilities=rule_evidence[validation_selector],
            dynamic_probabilities=dynamic_evidence[validation_selector],
            pose_reliability=pose_reliability[validation_selector],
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
        action_probabilities=all_probabilities,
        landing_probabilities=predicted_lying_probabilities,
        bend_probabilities=predicted_bend_probabilities,
        rule_probabilities=rule_evidence,
        dynamic_probabilities=dynamic_evidence,
        pose_reliability=pose_reliability,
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
        "schema_version": 3,
        "sequence_schema_version": sequence_schema_version,
        "event_protocol": (
            "source_intervals_v2"
            if protocol_metadata is not None
            else "legacy_endpoint_labels"
        ),
        "requested_split": args.split,
        "evaluated_split": evaluated_split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": str(device),
        "tuning_source": (
            str(Path(args.frozen_tuning_from).resolve())
            if args.frozen_tuning_from
            else "dataset_validation_split"
        ),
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
        "landing_binary": binary_metrics(
            lying_truth[selector],
            predicted_lying_probabilities[selector] >= 0.5,
        ),
        "events": {
            "rule": _event_report(
                sources,
                end_times,
                truth_flags,
                rule_flags_all,
                selector,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
            "tcn": _event_report(
                sources,
                end_times,
                truth_flags,
                tcn_flags,
                selector,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
            "tcn_state_machine": _event_report(
                sources,
                end_times,
                truth_flags,
                state_flags,
                selector,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
                protocol_metadata=protocol_metadata,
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
                protocol_metadata=protocol_metadata,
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
                protocol_metadata=protocol_metadata,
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
                protocol_metadata=protocol_metadata,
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
    report["pose_coverage"] = _pose_coverage_report(
        window_pose_coverage,
        selector,
        modalities,
    )
    report["worst_domain"] = _worst_domain_report(
        report["event_stratified"]["dataset"]
    )

    if args.baseline_checkpoint:
        (
            baseline_probabilities,
            baseline_event_probabilities,
            baseline_lying_probabilities,
            baseline_bend_probabilities,
            baseline_labels,
            _,
        ) = (
            _load_checkpoint_predictions(
                args.baseline_checkpoint,
                features,
                device,
            )
        )
        if baseline_labels != labels:
            raise RuntimeError("Baseline and augmented checkpoints differ in labels")
        baseline_tuning = _tune_threshold(
            baseline_event_probabilities[validation_selector],
            truth_flags[validation_selector],
            args.minimum_fall_recall,
            args.minimum_threshold,
        )
        baseline_threshold = float(baseline_tuning["threshold"])
        baseline_predictions = baseline_probabilities.argmax(axis=1)
        baseline_fall = baseline_event_probabilities >= baseline_threshold
        baseline_lying_flags = feature_lying_flags | (
            baseline_lying_probabilities >= 0.5
        )
        baseline_state_tuning = _tune_state_machine(
            baseline_event_probabilities[validation_selector],
            baseline_predictions[validation_selector],
            labels,
            sources[validation_selector],
            end_times[validation_selector],
            baseline_lying_flags[validation_selector],
            truth_flags[validation_selector],
            action_probabilities=baseline_probabilities[validation_selector],
            landing_probabilities=baseline_lying_probabilities[
                validation_selector
            ],
            bend_probabilities=baseline_bend_probabilities[
                validation_selector
            ],
            rule_probabilities=rule_evidence[validation_selector],
            dynamic_probabilities=dynamic_evidence[validation_selector],
            pose_reliability=pose_reliability[validation_selector],
            minimum_recall=args.minimum_fall_recall,
            minimum_threshold=args.minimum_threshold,
            event_gap=args.event_gap,
            match_tolerance=args.match_tolerance,
        )
        baseline_state = _state_machine_flags(
            baseline_event_probabilities,
            baseline_predictions,
            labels,
            sources,
            end_times,
            baseline_lying_flags,
            baseline_state_tuning["settings"],
            action_probabilities=baseline_probabilities,
            landing_probabilities=baseline_lying_probabilities,
            bend_probabilities=baseline_bend_probabilities,
            rule_probabilities=rule_evidence,
            dynamic_probabilities=dynamic_evidence,
            pose_reliability=pose_reliability,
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
            "tcn_without_augmentation_events": _event_report(
                sources,
                end_times,
                truth_flags,
                baseline_fall,
                selector,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
                protocol_metadata=protocol_metadata,
            ),
            "tcn_state_machine_without_augmentation_events": _event_report(
                sources,
                end_times,
                truth_flags,
                baseline_state,
                selector,
                max_gap=args.event_gap,
                match_tolerance=args.match_tolerance,
                protocol_metadata=protocol_metadata,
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
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "sequence_schema_version": report[
                    "sequence_schema_version"
                ],
                "event_protocol": report["event_protocol"],
                "evaluated_split": report["evaluated_split"],
                "checkpoint": report["checkpoint"],
                "classification": {
                    "accuracy": report["classification"]["accuracy"],
                    "macro_f1": report["classification"]["macro_f1"],
                },
                "events": {
                    key: {
                        metric: values.get(metric)
                        for metric in (
                            "precision",
                            "recall",
                            "f1",
                            "false_alarms_per_hour",
                            "evaluated_hours",
                            "mean_alarm_delay_s",
                        )
                    }
                    for key, values in report["events"].items()
                },
                "pose_coverage": report["pose_coverage"],
                "worst_domain": report["worst_domain"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"Metrics written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
