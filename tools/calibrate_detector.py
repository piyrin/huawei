from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.metrics import classification_report
from fall_detector.config import load_config, modality_profile
from tools.evaluate import (
    _event_report,
    _load_checkpoint_predictions,
    _resolve_device,
    _state_machine_flags,
    _window_evidence,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Jointly calibrate event, ADL-veto and rescue thresholds using "
            "schema-v2 validation data only."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config",
        default="configs/competition.yaml",
        help="Config supplying the frozen modality preprocessing profile.",
    )
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--minimum-event-recall", type=float, default=0.80)
    parser.add_argument("--minimum-event-precision", type=float, default=0.50)
    parser.add_argument("--minimum-event-f1", type=float, default=0.60)
    parser.add_argument("--minimum-bend-f1", type=float, default=0.50)
    parser.add_argument("--minimum-sit-f1", type=float, default=0.80)
    parser.add_argument("--minimum-lie-f1", type=float, default=0.70)
    parser.add_argument("--maximum-mean-delay", type=float, default=1.0)
    parser.add_argument("--event-gap", type=float, default=1.0)
    parser.add_argument("--match-tolerance", type=float, default=1.0)
    return parser


def _protocol_metadata(payload: Any) -> dict[str, np.ndarray]:
    return {
        "event_sources": payload["event_sources"].astype(str),
        "event_start_times": payload["event_start_times"].astype(np.float32),
        "event_end_times": payload["event_end_times"].astype(np.float32),
        "event_observable": payload["event_observable"].astype(bool),
        "source_ids": payload["source_ids"].astype(str),
        "source_durations": payload["source_durations"].astype(np.float32),
    }


def _delay(metrics: dict[str, object]) -> float:
    value = metrics.get("mean_alarm_delay_s")
    return float(value) if value is not None else float("inf")


def main() -> int:
    args = build_parser().parse_args()
    device = _resolve_device(args.device)
    detector_config = load_config(args.config)
    with np.load(args.dataset, allow_pickle=False) as payload:
        schema = (
            int(payload["schema_version"].item())
            if "schema_version" in payload
            else 1
        )
        if schema < 2:
            raise RuntimeError("Calibration requires sequence schema v2")
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = np.char.lower(payload["splits"].astype(str))
        variants = payload["variants"].astype(str)
        augmented = payload["feature_augmented"].astype(bool)
        modalities = payload["modalities"].astype(str)
        sources = payload["sources"].astype(str)
        end_times = payload["end_times"].astype(np.float32)
        event_targets = payload["event_targets"].astype(bool)
        protocol = _protocol_metadata(payload)
    if np.any(splits == "test"):
        raise RuntimeError(
            "Calibration artifact must physically exclude the test split"
        )
    selector = (
        (splits == args.split.lower())
        & (variants == "original")
        & ~augmented
    )
    if not np.any(selector):
        raise RuntimeError(f"No original samples for split: {args.split}")

    (
        action_probabilities,
        event_probabilities,
        landing_probabilities,
        bend_probabilities,
        labels,
        checkpoint,
    ) = _load_checkpoint_predictions(args.checkpoint, features, device)
    label_to_index = {label: index for index, label in enumerate(labels)}
    targets = np.asarray(
        [label_to_index[label] for label in text_labels],
        dtype=np.int64,
    )
    predictions = action_probabilities.argmax(axis=1)
    actions = classification_report(
        targets[selector],
        predictions[selector],
        labels,
    )
    per_class = actions["per_class"]
    action_gates = {
        "bend": float(per_class.get("bend", {}).get("f1", 0.0))
        >= args.minimum_bend_f1,
        "sit": float(per_class.get("sit", {}).get("f1", 0.0))
        >= args.minimum_sit_f1,
        "lie": float(per_class.get("lie", {}).get("f1", 0.0))
        >= args.minimum_lie_f1,
    }
    feature_lying = features[:, -1, 58] >= 0.5
    rule, dynamic, reliability = _window_evidence(features)

    profiles: dict[str, object] = {}
    for modality in sorted(set(modalities[selector].tolist())):
        selected = selector & (modalities == modality)
        local_selector = np.ones(int(selected.sum()), dtype=bool)
        modality_actions = classification_report(
            targets[selected],
            predictions[selected],
            labels,
        )
        modality_per_class = modality_actions["per_class"]
        modality_action_gates = {
            "bend": float(
                modality_per_class.get("bend", {}).get("f1", 0.0)
            )
            >= args.minimum_bend_f1,
            "sit": float(
                modality_per_class.get("sit", {}).get("f1", 0.0)
            )
            >= args.minimum_sit_f1,
            "lie": float(
                modality_per_class.get("lie", {}).get("f1", 0.0)
            )
            >= args.minimum_lie_f1,
        }
        best: tuple[
            tuple[float, ...],
            dict[str, float | int],
            dict[str, object],
        ] | None = None
        for confirm_threshold in (0.15, 0.25, 0.35, 0.45, 0.60):
            for confirm_frames in (1, 2, 3):
                for adl_veto in (0.65, 0.75, 0.85):
                    for rule_rescue in (0.70, 0.82):
                        for low_reliability_frames in (2, 3):
                            settings: dict[str, float | int] = {
                                "suspect_threshold": max(
                                    0.05,
                                    confirm_threshold - 0.15,
                                ),
                                "confirm_threshold": confirm_threshold,
                                "reset_threshold": max(
                                    0.03,
                                    confirm_threshold - 0.35,
                                ),
                                "confirm_frames": confirm_frames,
                                "reset_frames": 3,
                                "lying_seconds": 0.4,
                                "lying_probability_threshold": 0.5,
                                "landing_probability_threshold": 0.5,
                                "confirmation_timeout": 1.5,
                                "adl_veto_threshold": adl_veto,
                                "high_confidence_threshold": 0.92,
                                "rule_rescue_threshold": rule_rescue,
                                "dynamic_rescue_threshold": 0.72,
                                "rule_rescue_frames": 2,
                                "low_reliability_threshold": 0.45,
                                "low_reliability_confirm_frames": (
                                    low_reliability_frames
                                ),
                                "recovery_frames": 3,
                                "recovery_seconds": 1.0,
                            }
                            flags = _state_machine_flags(
                                event_probabilities[selected],
                                predictions[selected],
                                labels,
                                sources[selected],
                                end_times[selected],
                                feature_lying[selected],
                                settings,
                                action_probabilities=(
                                    action_probabilities[selected]
                                ),
                                landing_probabilities=(
                                    landing_probabilities[selected]
                                ),
                                bend_probabilities=(
                                    bend_probabilities[selected]
                                ),
                                rule_probabilities=rule[selected],
                                dynamic_probabilities=dynamic[selected],
                                pose_reliability=reliability[selected],
                            )
                            metrics = _event_report(
                                sources[selected],
                                end_times[selected],
                                event_targets[selected],
                                flags,
                                local_selector,
                                max_gap=args.event_gap,
                                match_tolerance=args.match_tolerance,
                                protocol_metadata=protocol,
                            )
                            delay = _delay(metrics)
                            event_gates = {
                                "precision": (
                                    float(metrics["precision"])
                                    >= args.minimum_event_precision
                                ),
                                "recall": (
                                    float(metrics["recall"])
                                    >= args.minimum_event_recall
                                ),
                                "f1": (
                                    float(metrics["f1"])
                                    >= args.minimum_event_f1
                                ),
                                "delay": (
                                    delay <= args.maximum_mean_delay
                                ),
                            }
                            all_event_gates = all(event_gates.values())
                            gate_count = sum(event_gates.values())
                            score = (
                                float(all_event_gates),
                                float(gate_count),
                                (
                                    -float(metrics["false_alarms_per_hour"])
                                    if all_event_gates
                                    else float(metrics["f1"])
                                ),
                                float(metrics["recall"]),
                                float(metrics["precision"]),
                                -delay,
                                -float(metrics["false_alarms_per_hour"]),
                            )
                            if best is None or score > best[0]:
                                best = (score, settings, metrics)
        assert best is not None
        best_delay = _delay(best[2])
        best_event_gates = {
            "precision": (
                float(best[2]["precision"])
                >= args.minimum_event_precision
            ),
            "recall": (
                float(best[2]["recall"])
                >= args.minimum_event_recall
            ),
            "f1": float(best[2]["f1"]) >= args.minimum_event_f1,
            "delay": best_delay <= args.maximum_mean_delay,
        }
        profiles[modality] = {
            "preprocessing": {
                "pose": modality_profile(
                    detector_config,
                    "pose",
                    modality,
                ),
                "infrared": modality_profile(
                    detector_config,
                    "infrared",
                    modality,
                ),
            },
            "settings": best[1],
            "validation_events": best[2],
            "action_validation": modality_actions,
            "action_gates": modality_action_gates,
            "event_gates": best_event_gates,
            "selection_score": list(best[0]),
            "all_gates_passed": bool(
                all(best_event_gates.values())
                and all(modality_action_gates.values())
            ),
        }

    report = {
        "schema_version": 1,
        "selection_scope": "validation_only",
        "test_split_accessed": False,
        "dataset": str(Path(args.dataset).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "preprocessing_config": str(Path(args.config).resolve()),
        "checkpoint_schema": checkpoint.get("checkpoint_schema"),
        "action_validation": actions,
        "action_gates": action_gates,
        "profiles": profiles,
        "continuous_adl_used": False,
        "continuous_adl_note": (
            "Short-clip false alarms are diagnostic only. Promotion still "
            "requires a separate frozen continuous-ADL report."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    console_profiles: dict[str, object] = {}
    for key, value in profiles.items():
        event_summary = {
            metric: value["validation_events"].get(metric)
            for metric in (
                "precision",
                "recall",
                "f1",
                "false_alarms_per_hour",
                "evaluated_hours",
                "mean_alarm_delay_s",
                "p95_alarm_delay_s",
            )
        }
        console_profiles[key] = {
            "all_gates_passed": value["all_gates_passed"],
            "event_gates": value["event_gates"],
            "action_gates": value["action_gates"],
            "events": event_summary,
        }
    print(json.dumps(console_profiles, ensure_ascii=False, indent=2))
    print(f"Calibration written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
