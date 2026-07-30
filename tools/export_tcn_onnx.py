from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.temporal.tcn import (
    LightweightTCN,
    MultiTaskTCN,
    MultiTaskTCNV3,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a trained TCN to ONNX.")
    parser.add_argument(
        "--checkpoint",
        default="models/temporal/tcn.pt",
    )
    parser.add_argument(
        "--output",
        default="models/temporal/tcn.onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--report",
        default="outputs/tcn_onnx_validation.json",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Require ONNX Runtime validation instead of treating it as optional",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    settings = checkpoint["model_config"]
    labels = list(checkpoint["labels"])
    architecture = str(
        settings.get(
            "architecture",
            checkpoint.get("checkpoint_schema", "single_task"),
        )
    )
    multitask_v3 = architecture == "multitask_tcn_v3"
    multitask = architecture in {
        "multitask_tcn",
        "multitask_tcn_v2",
        "multitask_tcn_v3",
    }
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
    model.eval()
    window_size = int(settings.get("window_size", 32))
    dummy = torch.randn(
        1,
        window_size,
        int(settings["input_features"]),
        dtype=torch.float32,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if multitask_v3:
        output_names = [
            "action_logits",
            "event_logit",
            "landing_logit",
            "bend_logit",
        ]
    elif multitask:
        output_names = ["action_logits", "event_logit", "lying_logit"]
    else:
        output_names = ["logits"]
    dynamic_axes = {
        "pose_features": {0: "batch"},
        **{name: {0: "batch"} for name in output_names},
    }
    torch.onnx.export(
        model,
        dummy,
        output,
        input_names=["pose_features"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    report: dict[str, object] = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "onnx": str(output.resolve()),
        "onnx_bytes": output.stat().st_size,
        "opset": args.opset,
        "input_shape": list(dummy.shape),
        "labels": labels,
        "architecture": architecture,
        "outputs": output_names,
        "onnxruntime_verified": False,
    }
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(output),
            providers=["CPUExecutionProvider"],
        )
        with torch.inference_mode():
            torch_raw = model(dummy)
            torch_outputs = (
                [item.numpy() for item in torch_raw]
                if multitask
                else [torch_raw.numpy()]
            )
        onnx_outputs = session.run(
            None,
            {"pose_features": dummy.numpy()},
        )
        errors = [
            float(np.max(np.abs(expected - actual)))
            for expected, actual in zip(
                torch_outputs,
                onnx_outputs,
                strict=True,
            )
        ]
        max_error = max(errors)
        report["onnxruntime_verified"] = True
        report["maximum_absolute_error"] = max_error
        report["per_output_maximum_absolute_error"] = dict(
            zip(output_names, errors, strict=True)
        )
        report["consistent"] = max_error <= 1e-4
        if max_error > 1e-4:
            raise RuntimeError(f"ONNX validation failed: max error {max_error}")
    except ImportError:
        report["validation_note"] = "onnxruntime is not installed"
        if args.verify:
            raise RuntimeError(
                "--verify was requested but onnxruntime is not installed"
            )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
