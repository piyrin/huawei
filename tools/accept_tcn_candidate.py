from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply fixed test acceptance gates to a TCN candidate."
    )
    parser.add_argument(
        "--baseline-metrics",
        default="outputs/formal/metrics.json",
    )
    parser.add_argument(
        "--candidate-metrics",
        default="outputs/model_optimization_v2/candidate_metrics.json",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default="models/temporal/tcn.pt",
    )
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument(
        "--output",
        default="outputs/model_optimization_v2/acceptance_report.json",
    )
    parser.add_argument("--minimum-event-recall", type=float, default=0.804)
    parser.add_argument("--minimum-event-f1", type=float, default=0.55)
    parser.add_argument(
        "--maximum-false-alarm-ratio",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--maximum-occlusion-f1-regression",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--maximum-mean-alarm-delay",
        type=float,
        default=1.0,
    )
    return parser


def _read(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _event_summary(payload: dict[str, Any]) -> dict[str, float]:
    event = payload["events"]["tcn_state_machine"]
    occlusion = payload["event_stratified"]["variant"]["occlusion"][
        "tcn_state_machine"
    ]
    kaggle = payload["event_stratified"]["dataset"][
        "kaggle:payutch/fall-video-dataset"
    ]["tcn_state_machine"]
    fall = payload["classification"]["per_class"]["fall"]
    return {
        "fall_precision": float(fall["precision"]),
        "fall_recall": float(fall["recall"]),
        "fall_f1": float(fall["f1"]),
        "event_precision": float(event["precision"]),
        "event_recall": float(event["recall"]),
        "event_f1": float(event["f1"]),
        "false_alarms_per_hour": float(event["false_alarms_per_hour"]),
        "mean_alarm_delay_s": float(event.get("mean_alarm_delay_s", float("inf"))),
        "occlusion_event_f1": float(occlusion["f1"]),
        "kaggle_weak_event_recall": float(kaggle["recall"]),
        "kaggle_weak_event_f1": float(kaggle["f1"]),
    }


def build_acceptance_report(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_checkpoint: str,
    candidate_checkpoint: str,
    minimum_event_recall: float,
    minimum_event_f1: float,
    maximum_false_alarm_ratio: float,
    maximum_occlusion_f1_regression: float,
    maximum_mean_alarm_delay: float = 1.0,
) -> dict[str, Any]:
    baseline_summary = _event_summary(baseline)
    candidate_summary = _event_summary(candidate)
    limits = {
        "minimum_event_recall": minimum_event_recall,
        "minimum_event_f1": minimum_event_f1,
        "maximum_false_alarms_per_hour": (
            baseline_summary["false_alarms_per_hour"]
            * maximum_false_alarm_ratio
        ),
        "minimum_occlusion_event_f1": (
            baseline_summary["occlusion_event_f1"]
            - maximum_occlusion_f1_regression
        ),
        "maximum_mean_alarm_delay_s": maximum_mean_alarm_delay,
    }
    gates = {
        "event_recall": (
            candidate_summary["event_recall"]
            >= limits["minimum_event_recall"]
        ),
        "event_f1": (
            candidate_summary["event_f1"] >= limits["minimum_event_f1"]
        ),
        "false_alarm_frequency": (
            candidate_summary["false_alarms_per_hour"]
            <= limits["maximum_false_alarms_per_hour"]
        ),
        "occlusion_event_f1": (
            candidate_summary["occlusion_event_f1"]
            >= limits["minimum_occlusion_event_f1"]
        ),
        "mean_alarm_delay": (
            candidate_summary["mean_alarm_delay_s"]
            <= limits["maximum_mean_alarm_delay_s"]
        ),
    }
    accepted = all(gates.values())
    deltas = {
        name: candidate_summary[name] - baseline_summary[name]
        for name in baseline_summary
    }
    return {
        "accepted": accepted,
        "selected_checkpoint": (
            candidate_checkpoint if accepted else baseline_checkpoint
        ),
        "decision": (
            "candidate_promoted"
            if accepted
            else "baseline_retained_no_regression"
        ),
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "delta_candidate_minus_baseline": deltas,
        "limits": limits,
        "gates": gates,
        "note": (
            "The candidate is promoted only when every fixed test gate passes. "
            "Kaggle remains an external weak-label diagnostic and is not an "
            "acceptance gate."
        ),
    }


def main() -> int:
    args = build_parser().parse_args()
    report = build_acceptance_report(
        _read(args.baseline_metrics),
        _read(args.candidate_metrics),
        baseline_checkpoint=str(Path(args.baseline_checkpoint).resolve()),
        candidate_checkpoint=str(Path(args.candidate_checkpoint).resolve()),
        minimum_event_recall=args.minimum_event_recall,
        minimum_event_f1=args.minimum_event_f1,
        maximum_false_alarm_ratio=args.maximum_false_alarm_ratio,
        maximum_occlusion_f1_regression=(
            args.maximum_occlusion_f1_regression
        ),
        maximum_mean_alarm_delay=args.maximum_mean_alarm_delay,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
