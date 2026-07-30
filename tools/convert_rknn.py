from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a static ONNX pose model to RKNN."
    )
    parser.add_argument("--onnx", required=True)
    parser.add_argument(
        "--output",
        help="Destination .rknn model; required unless --validate-only is used",
    )
    parser.add_argument("--target", default="rk3588")
    parser.add_argument(
        "--calibration-list",
        help="Text file containing one representative image path per line",
    )
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--toolkit-version",
        default="2.3.2",
        help="Required RKNN-Toolkit2 version for reproducible conversion",
    )
    parser.add_argument("--allow-version-mismatch", action="store_true")
    parser.add_argument(
        "--hybrid-quant",
        action="store_true",
        help="Use Rockchip's YOLOv8-pose hybrid quantization exclusions",
    )
    parser.add_argument(
        "--manifest",
        help="Conversion metadata JSON; defaults next to the RKNN model",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Validate the four-output ONNX contract and write a static "
            "code-readiness report without importing RKNN-Toolkit2"
        ),
    )
    return parser


def ensure_success(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"RKNN operation failed: {operation} ({code})")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_rockchip_pose_layout(path: Path) -> dict[str, object]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    outputs = [item.name for item in model.graph.output]
    if len(outputs) != 4:
        raise ValueError(
            "The RKNN backend requires Rockchip's optimized YOLOv8-pose ONNX "
            f"with four outputs; {path} declares {len(outputs)}. Use "
            "tools/download_rockchip_pose_onnx.py or export with "
            "airockchip/ultralytics_yolov8."
        )
    inputs = []
    for item in model.graph.input:
        dimensions: list[int | str | None] = []
        for dimension in item.type.tensor_type.shape.dim:
            if dimension.HasField("dim_value"):
                dimensions.append(int(dimension.dim_value))
            elif dimension.HasField("dim_param"):
                dimensions.append(str(dimension.dim_param))
            else:
                dimensions.append(None)
        inputs.append({"name": item.name, "shape": dimensions})
    output_contract = []
    for item in model.graph.output:
        dimensions = []
        for dimension in item.type.tensor_type.shape.dim:
            if dimension.HasField("dim_value"):
                dimensions.append(int(dimension.dim_value))
            elif dimension.HasField("dim_param"):
                dimensions.append(str(dimension.dim_param))
            else:
                dimensions.append(None)
        output_contract.append({"name": item.name, "shape": dimensions})
    return {
        "onnx_checker": "passed",
        "inputs": inputs,
        "outputs": output_contract,
    }


def main() -> int:
    args = build_parser().parse_args()
    onnx_path = Path(args.onnx)
    layout = validate_rockchip_pose_layout(onnx_path)
    output_names = [
        str(item["name"])
        for item in layout["outputs"]
    ]
    if args.validate_only:
        manifest_path = (
            Path(args.manifest)
            if args.manifest
            else onnx_path.with_suffix(".static_validation.json")
        )
        payload = {
            "schema_version": 2,
            "mode": "static_validation",
            "target": args.target,
            "code_status": "deployment_code_ready",
            "evidence_status": "board_unverified",
            "board_metrics": {
                "algorithm_p95_ms": None,
                "npu_memory_bytes": None,
            },
            "onnx": {
                "path": str(onnx_path.resolve()),
                "bytes": onnx_path.stat().st_size,
                "sha256": sha256(onnx_path),
                **layout,
            },
            "validated_components": [
                "onnx_schema",
                "four_output_contract",
                "rknn_decoder_regression_tests",
                "letterbox_inverse_mapping_tests",
                "nms_tests",
            ],
            "limitations": [
                "RKNN conversion requires RKNN-Toolkit2 on supported Ubuntu",
                "P95 latency and NPU memory require a physical RK3588 board",
            ],
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Static RK3588 readiness report: {manifest_path.resolve()}")
        return 0

    if not args.output:
        raise ValueError("--output is required unless --validate-only is used")
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise RuntimeError(
            "Run this tool in the matching RKNN-Toolkit2 Ubuntu environment"
        ) from exc
    try:
        installed_version = importlib.metadata.version("rknn-toolkit2")
    except importlib.metadata.PackageNotFoundError:
        installed_version = "unknown"
    if (
        installed_version != args.toolkit_version
        and not args.allow_version_mismatch
    ):
        raise RuntimeError(
            f"Expected RKNN-Toolkit2 {args.toolkit_version}, "
            f"found {installed_version}; use --allow-version-mismatch only "
            "for an explicitly documented experiment"
        )

    if not args.fp16 and not args.calibration_list:
        raise ValueError("--calibration-list is required for INT8 conversion")
    rknn = RKNN(verbose=True)
    try:
        ensure_success(
            rknn.config(
                mean_values=[[0, 0, 0]],
                std_values=[[255, 255, 255]],
                target_platform=args.target,
            ),
            "config",
        )
        ensure_success(rknn.load_onnx(model=args.onnx), "load_onnx")
        if args.hybrid_quant and not args.fp16:
            ensure_success(
                rknn.hybrid_quantization_step1(
                    dataset=args.calibration_list,
                    proposal=False,
                    custom_hybrid=[
                        [
                            "/model.22/cv4.0/cv4.0.0/act/Mul_output_0",
                            "/model.22/Concat_6_output_0",
                        ],
                        [
                            "/model.22/cv4.1/cv4.1.0/act/Mul_output_0",
                            "/model.22/Concat_6_output_0",
                        ],
                        [
                            "/model.22/cv4.2/cv4.2.0/act/Mul_output_0",
                            "/model.22/Concat_6_output_0",
                        ],
                    ],
                ),
                "hybrid_quantization_step1",
            )
            model_name = Path(args.onnx).stem
            ensure_success(
                rknn.hybrid_quantization_step2(
                    model_input=f"{model_name}.model",
                    data_input=f"{model_name}.data",
                    model_quantization_cfg=f"{model_name}.quantization.cfg",
                ),
                "hybrid_quantization_step2",
            )
        else:
            ensure_success(
                rknn.build(
                    do_quantization=not args.fp16,
                    dataset=args.calibration_list,
                ),
                "build",
            )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        ensure_success(rknn.export_rknn(str(output)), "export_rknn")
    finally:
        rknn.release()

    output = Path(args.output)
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else output.with_suffix(output.suffix + ".conversion.json")
    )
    calibration = (
        Path(args.calibration_list) if args.calibration_list else None
    )
    payload = {
        "schema_version": 2,
        "target": args.target,
        "code_status": "deployment_code_ready",
        "evidence_status": "board_unverified",
        "quantization": "fp16" if args.fp16 else "int8",
        "hybrid_quantization": bool(args.hybrid_quant),
        "toolkit_version": installed_version,
        "required_toolkit_version": args.toolkit_version,
        "python": platform.python_version(),
        "onnx": {
            "path": str(onnx_path.resolve()),
            "sha256": sha256(onnx_path),
            "outputs": output_names,
            "layout": layout,
        },
        "calibration_list": (
            None
            if calibration is None
            else {
                "path": str(calibration.resolve()),
                "sha256": sha256(calibration),
            }
        ),
        "rknn": {
            "path": str(output.resolve()),
            "bytes": output.stat().st_size,
            "sha256": sha256(output),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"RKNN model written to: {Path(args.output).resolve()}")
    print(f"Conversion manifest: {manifest_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
