from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.temporal.tcn import LightweightTCN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the lightweight TCN.")
    parser.add_argument("--dataset", default="data/features/sequences.npz")
    parser.add_argument("--output", default="models/temporal/tcn.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _indices_for_split(splits: np.ndarray, name: str) -> np.ndarray:
    return np.flatnonzero(np.char.lower(splits.astype(str)) == name)


def main() -> int:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with np.load(args.dataset, allow_pickle=False) as payload:
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = payload["splits"].astype(str)

    label_names = sorted(np.unique(text_labels).tolist())
    label_to_index = {label: index for index, label in enumerate(label_names)}
    targets = np.asarray(
        [label_to_index[label] for label in text_labels], dtype=np.int64
    )

    train_indices = _indices_for_split(splits, "train")
    val_indices = _indices_for_split(splits, "val")
    if len(train_indices) == 0:
        raise RuntimeError("Dataset contains no train samples")
    if len(val_indices) == 0:
        shuffled = train_indices.copy()
        np.random.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * 0.2)))
        val_indices = shuffled[:val_count]
        train_indices = shuffled[val_count:]
    if len(train_indices) == 0:
        raise RuntimeError("Not enough samples to create train/validation sets")

    feature_mean = features[train_indices].mean(axis=(0, 1))
    feature_std = features[train_indices].std(axis=(0, 1))
    normalized = (features - feature_mean) / np.maximum(feature_std, 1e-6)

    def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.from_numpy(normalized[indices]),
            torch.from_numpy(targets[indices]),
        )
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
        )

    train_loader = make_loader(train_indices, shuffle=True)
    val_loader = make_loader(val_indices, shuffle=False)
    model = LightweightTCN(
        input_features=features.shape[-1],
        channels=args.channels,
        classes=len(label_names),
        dropout=args.dropout,
    ).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate
    )
    loss_function = nn.CrossEntropyLoss()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(args.device)
            batch_targets = batch_targets.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = loss_function(logits, batch_targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(batch_features)

        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for batch_features, batch_targets in val_loader:
                batch_features = batch_features.to(args.device)
                batch_targets = batch_targets.to(args.device)
                predictions = model(batch_features).argmax(dim=1)
                correct += int((predictions == batch_targets).sum().item())
                total += len(batch_features)
        accuracy = correct / max(1, total)
        average_loss = train_loss / len(train_indices)
        print(
            f"epoch={epoch:03d} loss={average_loss:.4f} "
            f"val_accuracy={accuracy:.4f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "labels": label_names,
                    "feature_mean": feature_mean.tolist(),
                    "feature_std": feature_std.tolist(),
                    "model_config": {
                        "input_features": int(features.shape[-1]),
                        "channels": args.channels,
                        "dropout": args.dropout,
                    },
                    "validation_accuracy": accuracy,
                },
                output,
            )

    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint written to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
