from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        return {}
    return json.loads(source.read_text(encoding="utf-8"))


def _gate(passed: bool, evidence: str, detail: str) -> dict[str, object]:
    return {
        "passed": bool(passed),
        "evidence": evidence,
        "detail": detail,
    }


def _run_tests() -> tuple[bool, str]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    combined = "\n".join(
        part.strip() for part in (result.stdout, result.stderr) if part.strip()
    )
    return result.returncode == 0, "\n".join(combined.splitlines()[-6:])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply every final competition hard gate in one command."
    )
    parser.add_argument("--profile", default="outputs/formal/model_profile.json")
    parser.add_argument("--metrics", default="outputs/formal/metrics.json")
    parser.add_argument(
        "--tcn-onnx", default="outputs/formal/tcn_onnx_validation.json"
    )
    parser.add_argument(
        "--pose-onnx", default="outputs/formal/pose_onnx_validation.json"
    )
    parser.add_argument(
        "--backend-consistency",
        default="outputs/formal/backend_consistency.json",
    )
    parser.add_argument(
        "--infrared-metrics",
        default="outputs/formal/infrared_metrics.json",
    )
    parser.add_argument(
        "--external-rgb-metrics",
        default="outputs/urfd/formal_metrics.json",
    )
    parser.add_argument(
        "--rknn-benchmark",
        default="outputs/formal/rknn_benchmark.json",
    )
    parser.add_argument(
        "--continuous-adl",
        default="outputs/formal/continuous_adl_metrics.json",
    )
    parser.add_argument(
        "--output", default="outputs/formal/final_gate.json"
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Do not execute the local unit-test suite.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write the report but return zero while external evidence is pending.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    profile = _load(args.profile)
    metrics = _load(args.metrics)
    tcn_onnx = _load(args.tcn_onnx)
    pose_onnx = _load(args.pose_onnx)
    consistency = _load(args.backend_consistency)
    infrared = _load(args.infrared_metrics)
    external_rgb = _load(args.external_rgb_metrics)
    rknn = _load(args.rknn_benchmark)
    continuous = _load(args.continuous_adl)

    combined = profile.get("combined", {})
    parameters = int(combined.get("parameters", 0))
    fp32_mib = float(combined.get("fp32_mib", 0.0))
    events = metrics.get("events", {}).get("tcn_state_machine", {})
    per_class = metrics.get("classification", {}).get("per_class", {})
    rknn_gates = rknn.get("gates", {})
    consistency_gates = consistency.get("gates", {})

    infrared_verified = (
        str(infrared.get("modality", "")).lower() in {"nir", "thermal"}
        and bool(infrared.get("independent_test", False))
        and int(infrared.get("videos", infrared.get("sample_count", 0))) > 0
    )
    infrared_events = infrared.get("events", {})
    infrared_pose = infrared.get("pose_coverage", {}) or {}
    external_rgb_events = (
        external_rgb.get("events", {}).get("tcn_state_machine", {})
    )
    external_rgb_sources = external_rgb_events.get("sources", {})
    external_rgb_independent = bool(external_rgb_sources) and all(
        str(source).lower().startswith("urfd:")
        for source in external_rgb_sources
    )
    board_verified = rknn.get("status") == "verified_board_run"
    backend_consistent = (
        consistency_gates.get("downstream_agreement_ge_95pct") is True
        and consistency_gates.get("keypoint_median_error_le_2pct") is True
        and consistency_gates.get("pose_coverage_difference_le_5pct") is True
    )
    tests_passed, test_detail = (
        (False, "skipped by request; final gate cannot pass")
        if args.skip_tests
        else _run_tests()
    )

    gates = {
        "parameters_le_20m": _gate(
            0 < parameters <= 20_000_000,
            args.profile,
            f"parameters={parameters}",
        ),
        "fp32_le_80mib": _gate(
            0.0 < fp32_mib <= 80.0,
            args.profile,
            f"fp32_mib={fp32_mib:.6f}",
        ),
        "event_recall_ge_0_80": _gate(
            float(events.get("recall", -1.0)) >= 0.80,
            args.metrics,
            f"recall={events.get('recall')}",
        ),
        "event_precision_ge_0_50": _gate(
            float(events.get("precision", -1.0)) >= 0.50,
            args.metrics,
            f"precision={events.get('precision')}",
        ),
        "event_f1_ge_0_60": _gate(
            float(events.get("f1", -1.0)) >= 0.60,
            args.metrics,
            f"f1={events.get('f1')}",
        ),
        "bend_f1_ge_0_50": _gate(
            float(per_class.get("bend", {}).get("f1", -1.0)) >= 0.50,
            args.metrics,
            f"bend_f1={per_class.get('bend', {}).get('f1')}",
        ),
        "sit_f1_ge_0_80": _gate(
            float(per_class.get("sit", {}).get("f1", -1.0)) >= 0.80,
            args.metrics,
            f"sit_f1={per_class.get('sit', {}).get('f1')}",
        ),
        "lie_f1_ge_0_70": _gate(
            float(per_class.get("lie", {}).get("f1", -1.0)) >= 0.70,
            args.metrics,
            f"lie_f1={per_class.get('lie', {}).get('f1')}",
        ),
        "mean_alarm_delay_le_1s": _gate(
            0.0 <= float(events.get("mean_alarm_delay_s", -1.0)) <= 1.0,
            args.metrics,
            f"mean_alarm_delay_s={events.get('mean_alarm_delay_s')}",
        ),
        "onnx_consistency": _gate(
            tcn_onnx.get("consistent") is True
            and pose_onnx.get("consistent") is True,
            f"{args.tcn_onnx}; {args.pose_onnx}",
            "TCN and pose reports must both be consistent.",
        ),
        "pytorch_onnx_rknn_consistency": _gate(
            backend_consistent,
            args.backend_consistency,
            "Requires >=95% label agreement, <=2% keypoint error and <=5pp coverage gap.",
        ),
        "true_infrared_independent_test": _gate(
            infrared_verified,
            args.infrared_metrics,
            "Requires independent NIR/thermal results; grayscale simulation is rejected.",
        ),
        "infrared_event_precision_ge_0_50": _gate(
            infrared_verified
            and float(infrared_events.get("precision", -1.0)) >= 0.50,
            args.infrared_metrics,
            f"precision={infrared_events.get('precision')}",
        ),
        "infrared_event_recall_ge_0_80": _gate(
            infrared_verified
            and float(infrared_events.get("recall", -1.0)) >= 0.80,
            args.infrared_metrics,
            f"recall={infrared_events.get('recall')}",
        ),
        "infrared_event_f1_ge_0_60": _gate(
            infrared_verified
            and float(infrared_events.get("f1", -1.0)) >= 0.60,
            args.infrared_metrics,
            f"f1={infrared_events.get('f1')}",
        ),
        "infrared_pose_coverage_ge_0_80": _gate(
            infrared_verified
            and float(infrared_pose.get("mean", -1.0)) >= 0.80,
            args.infrared_metrics,
            f"pose_coverage_mean={infrared_pose.get('mean')}",
        ),
        "external_rgb_independent_test": _gate(
            external_rgb_independent,
            args.external_rgb_metrics,
            "Requires a frozen URFD Camera-0 RGB evaluation.",
        ),
        "external_rgb_event_recall_ge_0_80": _gate(
            external_rgb_independent
            and float(external_rgb_events.get("recall", -1.0)) >= 0.80,
            args.external_rgb_metrics,
            f"recall={external_rgb_events.get('recall')}",
        ),
        "external_rgb_event_precision_ge_0_50": _gate(
            external_rgb_independent
            and float(external_rgb_events.get("precision", -1.0)) >= 0.50,
            args.external_rgb_metrics,
            f"precision={external_rgb_events.get('precision')}",
        ),
        "external_rgb_event_f1_ge_0_60": _gate(
            external_rgb_independent
            and float(external_rgb_events.get("f1", -1.0)) >= 0.60,
            args.external_rgb_metrics,
            f"f1={external_rgb_events.get('f1')}",
        ),
        "rk3588_algorithm_p95_le_100ms": _gate(
            board_verified
            and rknn_gates.get("algorithm_p95_le_100ms") is True,
            args.rknn_benchmark,
            "Requires a verified native-1080P RK3588 board run.",
        ),
        "rknn_and_npu_memory_le_20mib": _gate(
            board_verified
            and rknn_gates.get("rknn_model_le_20mib") is True
            and rknn_gates.get("npu_total_le_20mib") is True,
            args.rknn_benchmark,
            "Requires RKNN file and RKNN_QUERY_MEM_SIZE total allocation.",
        ),
        "continuous_adl_false_alarms_le_1_per_hour": _gate(
            continuous.get("gate_le_1_per_hour") is True
            and continuous.get("evaluation_role")
            == "frozen-independent-holdout"
            and continuous.get("real_video") is True
            and continuous.get("metadata_valid") is True
            and float(continuous.get("total_hours", 0.0)) >= 1.0,
            args.continuous_adl,
            (
                "Requires >=1 hour of hashed, metadata-audited, real no-fall "
                "video from a frozen independent holdout."
            ),
        ),
        "unit_tests": _gate(
            tests_passed,
            "python -m unittest discover -s tests -v",
            test_detail,
        ),
    }
    passed = all(bool(item["passed"]) for item in gates.values())
    report = {
        "schema_version": 2,
        "passed": passed,
        "allow_incomplete": bool(args.allow_incomplete),
        "gates": gates,
        "summary": {
            "passed": sum(bool(item["passed"]) for item in gates.values()),
            "failed_or_missing": sum(
                not bool(item["passed"]) for item in gates.values()
            ),
            "total": len(gates),
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if passed or args.allow_incomplete:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
