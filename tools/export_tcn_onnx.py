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

from fall_detector.temporal.tcn import LightweightTCN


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
    model = LightweightTCN(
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
    torch.onnx.export(
        model,
        dummy,
        output,
        input_names=["pose_features"],
        output_names=["logits"],
        dynamic_axes={
            "pose_features": {0: "batch"},
            "logits": {0: "batch"},
        },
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
        "onnxruntime_verified": False,
    }
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(output),
            providers=["CPUExecutionProvider"],
        )
        with torch.inference_mode():
            torch_output = model(dummy).numpy()
        onnx_output = session.run(
            None,
            {"pose_features": dummy.numpy()},
        )[0]
        max_error = float(np.max(np.abs(torch_output - onnx_output)))
        report["onnxruntime_verified"] = True
        report["maximum_absolute_error"] = max_error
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
