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
    parser = argparse.ArgumentParser(description="Evaluate a TCN checkpoint.")
    parser.add_argument("--dataset", default="data/features/sequences.npz")
    parser.add_argument("--checkpoint", default="models/temporal/tcn.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--fall-label", default="fall")
    parser.add_argument("--output", default="outputs/tcn_metrics.json")
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    with np.load(args.dataset, allow_pickle=False) as payload:
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = np.char.lower(payload["splits"].astype(str))

    indices = np.flatnonzero(splits == args.split.lower())
    if len(indices) == 0 and args.split.lower() == "test":
        indices = np.flatnonzero(splits == "val")
    if len(indices) == 0:
        raise RuntimeError(f"No samples found for split: {args.split}")

    checkpoint = torch.load(
        args.checkpoint, map_location=args.device, weights_only=True
    )
    labels = list(checkpoint["labels"])
    label_to_index = {label: index for index, label in enumerate(labels)}
    unknown = sorted(set(text_labels[indices]) - set(labels))
    if unknown:
        raise RuntimeError(f"Checkpoint does not contain labels: {unknown}")

    settings = checkpoint["model_config"]
    model = LightweightTCN(
        input_features=int(settings["input_features"]),
        channels=int(settings["channels"]),
        classes=len(labels),
        dropout=float(settings["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()

    feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    feature_std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    values = (features[indices] - feature_mean) / np.maximum(feature_std, 1e-6)
    with torch.inference_mode():
        predictions = (
            model(torch.from_numpy(values).to(args.device))
            .argmax(dim=1)
            .cpu()
            .numpy()
        )
    targets = np.asarray(
        [label_to_index[label] for label in text_labels[indices]],
        dtype=np.int64,
    )

    accuracy = float(np.mean(predictions == targets))
    metrics: dict[str, object] = {
        "split": args.split,
        "samples": int(len(indices)),
        "accuracy": accuracy,
        "labels": labels,
    }
    if args.fall_label in label_to_index:
        fall_index = label_to_index[args.fall_label]
        true_positive = int(
            np.sum((predictions == fall_index) & (targets == fall_index))
        )
        false_positive = int(
            np.sum((predictions == fall_index) & (targets != fall_index))
        )
        false_negative = int(
            np.sum((predictions != fall_index) & (targets == fall_index))
        )
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        metrics["fall"] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
        }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Metrics written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
