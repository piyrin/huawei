from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CODE_STATUSES = {"implemented", "partial", "not_implemented"}
EVIDENCE_STATUSES = {"verified", "partial", "unverified"}


def _load(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    source = Path(path)
    if not source.is_file():
        return {}
    return json.loads(source.read_text(encoding="utf-8"))


def _item(
    requirement: str,
    *,
    code_status: str,
    evidence_status: str,
    evidence: list[str],
    note: str,
) -> dict[str, object]:
    if code_status not in CODE_STATUSES:
        raise ValueError(code_status)
    if evidence_status not in EVIDENCE_STATUSES:
        raise ValueError(evidence_status)
    return {
        "requirement": requirement,
        "code_status": code_status,
        "evidence_status": evidence_status,
        "evidence": evidence,
        "note": note,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a competition compliance matrix that keeps code "
            "readiness separate from measured evidence."
        )
    )
    parser.add_argument(
        "--profile",
        default="outputs/formal/model_profile.json",
    )
    parser.add_argument(
        "--metrics",
        default="outputs/formal/metrics.json",
    )
    parser.add_argument(
        "--infrared-metrics",
        default="outputs/formal/infrared_metrics.json",
    )
    parser.add_argument(
        "--rknn-static",
        default="outputs/formal/rknn_static_validation.json",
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
        "--output",
        default="outputs/formal/compliance_status.json",
    )
    return parser


def _profile_values(profile: dict[str, Any]) -> tuple[int, int]:
    combined = profile.get("combined", profile.get("total", {}))
    parameters = int(
        combined.get(
            "parameters",
            profile.get("total_parameters", 0),
        )
    )
    fp32_bytes = int(
        combined.get(
            "theoretical_fp32_bytes",
            float(combined.get("fp32_mib", 0.0)) * 1024 * 1024,
        )
    )
    return parameters, fp32_bytes


def main() -> int:
    args = build_parser().parse_args()
    profile = _load(args.profile)
    metrics = _load(args.metrics)
    infrared = _load(args.infrared_metrics)
    rknn_static = _load(args.rknn_static)
    rknn_board = _load(args.rknn_benchmark)
    continuous_adl = _load(args.continuous_adl)

    parameters, fp32_bytes = _profile_values(profile)
    size_measured = parameters > 0 and fp32_bytes > 0
    size_passed = (
        size_measured
        and parameters <= 20_000_000
        and fp32_bytes <= 80 * 1024 * 1024
    )

    ir_modality = str(infrared.get("modality", "")).lower()
    ir_samples = int(
        infrared.get("videos", infrared.get("sample_count", 0))
    )
    ir_verified = (
        ir_modality in {"nir", "thermal"}
        and ir_samples > 0
        and bool(infrared.get("independent_test", False))
    )

    static_ready = (
        rknn_static.get("code_status") == "deployment_code_ready"
        and rknn_static.get("onnx", {}).get("onnx_checker") == "passed"
    )
    board_verified = rknn_board.get("status") == "verified_board_run"
    rknn_gates = rknn_board.get("gates", {})
    latency_passed = (
        board_verified
        and rknn_gates.get("algorithm_p95_le_100ms") is True
    )
    memory_passed = (
        board_verified
        and rknn_gates.get("rknn_model_le_20mib") is True
        and rknn_gates.get("npu_total_le_20mib") is True
    )

    event = metrics.get(
        "event",
        metrics.get(
            "event_metrics",
            metrics.get("events", {}).get("tcn_state_machine", {}),
        ),
    )
    event_measured = bool(event) or bool(metrics)
    event_recall = float(event.get("recall", 0.0))
    event_precision = float(event.get("precision", 0.0))
    event_f1 = float(event.get("f1", 0.0))
    action_per_class = metrics.get("classification", {}).get(
        "per_class",
        metrics.get("per_class", {}),
    )
    bend_f1 = float(action_per_class.get("bend", {}).get("f1", 0.0))
    sit_f1 = float(action_per_class.get("sit", {}).get("f1", 0.0))
    lie_f1 = float(action_per_class.get("lie", {}).get("f1", 0.0))
    recognition_gate = (
        event_recall >= 0.80
        and event_precision >= 0.50
        and event_f1 >= 0.60
        and bend_f1 >= 0.50
        and sit_f1 >= 0.80
        and lie_f1 >= 0.70
    )

    adl_rate = continuous_adl.get(
        "false_alarms_per_hour",
        continuous_adl.get("events_per_hour"),
    )
    adl_synthetic = (
        continuous_adl.get("stream_type")
        == "synthetic_concatenated_adl"
    )
    adl_passed = (
        adl_rate is not None
        and float(adl_rate) <= 5.0
        and adl_synthetic
    )

    items = [
        _item(
            "纯视觉输入，不依赖深度图或穿戴设备",
            code_status="implemented",
            evidence_status="verified",
            evidence=[
                "src/fall_detector/pipeline.py",
                "tools/prepare_urfd.py",
            ],
            note=(
                "运行链只接收图像帧；URFD深度姿态值只作为测试标签元数据，"
                "不会进入训练特征或推理输入。"
            ),
        ),
        _item(
            "支持可见光与真实红外",
            code_status="implemented",
            evidence_status="verified" if ir_verified else "partial",
            evidence=(
                [args.infrared_metrics]
                if ir_verified
                else [
                    "src/fall_detector/infrared.py",
                    "tools/prepare_unn6.py",
                ]
            ),
            note=(
                "已完成RGB/NIR/thermal统一代码链并获得独立真红外结果。"
                if ir_verified
                else "代码链已完成；缺可访问且标签明确的真红外独立结果。"
            ),
        ),
        _item(
            "模型参数≤20M且FP32≤80MB",
            code_status="implemented",
            evidence_status=(
                "verified"
                if size_passed
                else ("partial" if size_measured else "unverified")
            ),
            evidence=[args.profile] if size_measured else [],
            note=(
                f"参数={parameters}，理论FP32字节={fp32_bytes}。"
                if size_measured
                else "缺少自动模型规模报告。"
            ),
        ),
        _item(
            "RK3588部署代码与四输出YOLOv8-Pose解码",
            code_status="implemented" if static_ready else "partial",
            evidence_status="partial" if static_ready else "unverified",
            evidence=(
                [
                    args.rknn_static,
                    "src/fall_detector/pose/rknn_backend.py",
                    "tests/test_rknn_backend.py",
                ]
                if static_ready
                else ["src/fall_detector/pose/rknn_backend.py"]
            ),
            note=(
                "ONNX合同、DFL、NMS与坐标逆映射已静态验证；真机未验证。"
                if static_ready
                else "存在后端代码，但静态合同报告尚未通过。"
            ),
        ),
        _item(
            "RK3588原生1080P输入算法P95≤100ms",
            code_status="implemented",
            evidence_status="verified" if latency_passed else "unverified",
            evidence=[args.rknn_benchmark] if board_verified else [],
            note=(
                "真机门禁通过。"
                if latency_passed
                else "无RK3588真机，不以PC耗时或官方参考FPS替代项目板测。"
            ),
        ),
        _item(
            "NPU运行时总分配≤20MB",
            code_status="implemented",
            evidence_status="verified" if memory_passed else "unverified",
            evidence=[args.rknn_benchmark] if board_verified else [],
            note=(
                "RKNN文件与NPU总分配均通过。"
                if memory_passed
                else "无RKNN_QUERY_MEM_SIZE真机结果，保持未验证。"
            ),
        ),
        _item(
            "跌倒、弯腰、坐下、躺卧等动作识别门槛",
            code_status="implemented",
            evidence_status=(
                "verified"
                if recognition_gate
                else ("partial" if event_measured else "unverified")
            ),
            evidence=[args.metrics] if event_measured else [],
            note=(
                "事件与困难动作门槛全部通过。"
                if recognition_gate
                else (
                    f"当前事件R/P/F1={event_recall:.3f}/"
                    f"{event_precision:.3f}/{event_f1:.3f}，"
                    f"bend/sit/lie F1={bend_f1:.3f}/{sit_f1:.3f}/{lie_f1:.3f}；"
                    "未通过项不得写为达标。"
                )
            ),
        ),
        _item(
            "合成公开ADL压力流误报≤5次/小时",
            code_status="implemented",
            evidence_status=(
                "verified"
                if adl_passed
                else ("partial" if adl_rate is not None else "unverified")
            ),
            evidence=[args.continuous_adl] if continuous_adl else [],
            note=(
                f"合成拼接ADL误报={float(adl_rate):.3f}次/小时。"
                if adl_rate is not None
                else "尚无合成公开ADL压力流报告。"
            ),
        ),
        _item(
            "本地实时报警、去重与事件短片",
            code_status="implemented",
            evidence_status="verified",
            evidence=[
                "src/fall_detector/alarm/events.py",
                "tests/test_alarm_events.py",
            ],
            note="JSONL、蜂鸣器、可选HTTP及5秒前/10秒后事件短片均有测试。",
        ),
        _item(
            "真实连续居家无跌倒录像误报证据",
            code_status="implemented",
            evidence_status="unverified",
            evidence=[],
            note=(
                "合成ADL压力流不得冒充真实连续居家录像；仍需至少1小时实拍数据。"
            ),
        ),
    ]

    report = {
        "schema_version": 2,
        "allowed_code_statuses": sorted(CODE_STATUSES),
        "allowed_evidence_statuses": sorted(EVIDENCE_STATUSES),
        "items": items,
        "summary": {
            "code_status": {
                status: sum(
                    item["code_status"] == status for item in items
                )
                for status in sorted(CODE_STATUSES)
            },
            "evidence_status": {
                status: sum(
                    item["evidence_status"] == status for item in items
                )
                for status in sorted(EVIDENCE_STATUSES)
            },
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
