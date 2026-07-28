from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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

from fall_detector.dataset import LABELS
from fall_detector.metrics import classification_report
from fall_detector.temporal.tcn import LightweightTCN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and select a reproducible lightweight TCN."
    )
    parser.add_argument("--dataset", default="data/features/sequences.npz")
    parser.add_argument("--output", default="models/temporal/tcn.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="42,52,62")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--minimum-fall-recall", type=float, default=0.90)
    parser.add_argument(
        "--validation-variant",
        default="original",
    )
    parser.add_argument(
        "--original-only",
        action="store_true",
        help="Exclude augmented training samples for the ablation baseline",
    )
    parser.add_argument(
        "--history",
        default="outputs/training_summary.json",
    )
    return parser


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _indices_for_split(splits: np.ndarray, name: str) -> np.ndarray:
    return np.flatnonzero(np.char.lower(splits.astype(str)) == name)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selection_score(
    report: dict[str, object],
    validation_loss: float,
    minimum_recall: float,
) -> tuple[float, float, float, float]:
    per_class = report["per_class"]
    fall = per_class.get("fall", {})
    recall = float(fall.get("recall", 0.0))
    fall_f1 = float(fall.get("f1", 0.0))
    macro_f1 = float(report["macro_f1"])
    if recall >= minimum_recall:
        return (1.0, macro_f1, fall_f1, -validation_loss)
    return (0.0, fall_f1, macro_f1, -validation_loss)


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    label_names: list[str],
) -> tuple[float, dict[str, object]]:
    model.eval()
    loss_sum = 0.0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_features)
            loss_sum += float(loss_function(logits, batch_targets).item()) * len(
                batch_features
            )
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(batch_targets.cpu().numpy())
    target_values = np.concatenate(targets)
    prediction_values = np.concatenate(predictions)
    report = classification_report(
        target_values,
        prediction_values,
        label_names,
    )
    return loss_sum / max(1, len(target_values)), report


def main() -> int:
    args = build_parser().parse_args()
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    dataset_path = Path(args.dataset)
    dataset_version = {
        "path": str(dataset_path.resolve()),
        "bytes": dataset_path.stat().st_size,
        "sha256": _sha256(dataset_path),
    }
    with np.load(dataset_path, allow_pickle=False) as payload:
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = np.char.lower(payload["splits"].astype(str))
        variants = (
            payload["variants"].astype(str)
            if "variants" in payload
            else np.repeat("original", len(features))
        )
        is_augmented = (
            payload["is_augmented"].astype(bool)
            if "is_augmented" in payload
            else variants != "original"
        )
        sources = (
            payload["base_sources"].astype(str)
            if "base_sources" in payload
            else payload["sources"].astype(str)
        )

    unknown_labels = sorted(set(text_labels) - set(LABELS))
    if unknown_labels:
        raise ValueError(f"Unknown canonical labels: {unknown_labels}")
    label_names = [label for label in LABELS if label in set(text_labels)]
    label_to_index = {label: index for index, label in enumerate(label_names)}
    targets = np.asarray(
        [label_to_index[label] for label in text_labels],
        dtype=np.int64,
    )

    train_mask = splits == "train"
    if args.original_only:
        train_mask &= ~is_augmented
    validation_mask = splits == "val"
    if np.any(validation_mask & (variants == args.validation_variant)):
        validation_mask &= variants == args.validation_variant
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    if not len(train_indices):
        raise RuntimeError("Dataset contains no selected train samples")
    if not len(validation_indices):
        raise RuntimeError("Dataset contains no selected validation samples")

    missing_train_labels = [
        label
        for label, index in label_to_index.items()
        if not np.any(targets[train_indices] == index)
    ]
    if missing_train_labels:
        raise RuntimeError(
            f"Training split is missing classes: {missing_train_labels}"
        )

    feature_mean = features[train_indices].mean(axis=(0, 1))
    feature_std = features[train_indices].std(axis=(0, 1))
    normalized = (features - feature_mean) / np.maximum(feature_std, 1e-6)

    counts = np.bincount(
        targets[train_indices],
        minlength=len(label_names),
    ).astype(np.float32)
    weights = len(train_indices) / np.maximum(
        counts * len(label_names),
        1.0,
    )
    weights = np.clip(weights, 0.25, 4.0)

    def make_loader(
        indices: np.ndarray,
        *,
        shuffle: bool,
        seed: int,
    ) -> DataLoader:
        dataset = TensorDataset(
            torch.from_numpy(normalized[indices]),
            torch.from_numpy(targets[indices]),
        )
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            generator=generator,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    best_overall: tuple[tuple[float, ...], Path] | None = None

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        train_loader = make_loader(train_indices, shuffle=True, seed=seed)
        validation_loader = make_loader(
            validation_indices,
            shuffle=False,
            seed=seed,
        )
        model = LightweightTCN(
            input_features=features.shape[-1],
            channels=args.channels,
            classes=len(label_names),
            dropout=args.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
        )
        loss_function = nn.CrossEntropyLoss(
            weight=torch.from_numpy(weights).to(device)
        )
        seed_output = output.with_name(f"{output.stem}_seed{seed}{output.suffix}")
        history: list[dict[str, object]] = []
        best_score: tuple[float, ...] | None = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0
            for batch_features, batch_targets in train_loader:
                batch_features = batch_features.to(device)
                batch_targets = batch_targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_features)
                loss = loss_function(logits, batch_targets)
                loss.backward()
                optimizer.step()
                train_loss += float(loss.item()) * len(batch_features)
            scheduler.step()

            validation_loss, report = _evaluate(
                model,
                validation_loader,
                loss_function,
                device,
                label_names,
            )
            average_loss = train_loss / len(train_indices)
            score = _selection_score(
                report,
                validation_loss,
                args.minimum_fall_recall,
            )
            row = {
                "epoch": epoch,
                "train_loss": average_loss,
                "validation_loss": validation_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "macro_f1": report["macro_f1"],
                "fall": report["per_class"].get("fall", {}),
                "selection_score": list(score),
            }
            history.append(row)
            print(
                f"seed={seed} epoch={epoch:03d} train_loss={average_loss:.4f} "
                f"val_loss={validation_loss:.4f} "
                f"macro_f1={float(report['macro_f1']):.4f} "
                f"fall_f1={float(row['fall'].get('f1', 0.0)):.4f} "
                f"fall_recall={float(row['fall'].get('recall', 0.0)):.4f}"
            )

            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch
                stale_epochs = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "labels": label_names,
                        "label_mapping": {
                            label: index
                            for index, label in enumerate(label_names)
                        },
                        "feature_mean": feature_mean.tolist(),
                        "feature_std": feature_std.tolist(),
                        "model_config": {
                            "input_features": int(features.shape[-1]),
                            "channels": args.channels,
                            "dropout": args.dropout,
                            "window_size": int(features.shape[1]),
                        },
                        "training_config": {
                            "seed": seed,
                            "epochs_requested": args.epochs,
                            "best_epoch": epoch,
                            "batch_size": args.batch_size,
                            "learning_rate": args.learning_rate,
                            "weight_decay": args.weight_decay,
                            "class_weights": weights.tolist(),
                            "minimum_fall_recall": args.minimum_fall_recall,
                            "original_only": args.original_only,
                        },
                        "data_summary": {
                            "dataset_version": dataset_version,
                            "train_samples": int(len(train_indices)),
                            "validation_samples": int(len(validation_indices)),
                            "train_sources": int(
                                len(set(sources[train_indices].tolist()))
                            ),
                            "validation_sources": int(
                                len(set(sources[validation_indices].tolist()))
                            ),
                        },
                        "validation_report": report,
                        "selection_score": list(score),
                    },
                    seed_output,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"seed={seed} early_stop epoch={epoch}")
                    break

        run = {
            "seed": seed,
            "checkpoint": str(seed_output.resolve()),
            "best_epoch": best_epoch,
            "selection_score": list(best_score or ()),
            "history": history,
        }
        runs.append(run)
        if best_score is not None and (
            best_overall is None or best_score > best_overall[0]
        ):
            best_overall = (best_score, seed_output)

    if best_overall is None:
        raise RuntimeError("Training did not produce a checkpoint")
    shutil.copyfile(best_overall[1], output)
    selected = torch.load(output, map_location="cpu", weights_only=True)
    summary = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "selected_checkpoint": str(output.resolve()),
        "selected_seed_checkpoint": str(best_overall[1].resolve()),
        "selected_seed": selected["training_config"]["seed"],
        "selected_validation_report": selected["validation_report"],
        "dataset_version": dataset_version,
        "label_mapping": selected["label_mapping"],
        "runs": runs,
    }
    history_path = Path(args.history)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Selected checkpoint: {output.resolve()}")
    print(f"Training summary: {history_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
