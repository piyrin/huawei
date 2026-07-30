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
from torch.nn import functional as F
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
    parser.add_argument(
        "--loss",
        choices=("cross_entropy", "focal"),
        default="cross_entropy",
    )
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument(
        "--class-weighting",
        choices=("inverse", "effective"),
        default="inverse",
    )
    parser.add_argument("--effective-beta", type=float, default=0.9999)
    parser.add_argument("--class-weight-cap", type=float, default=4.0)
    parser.add_argument("--fall-weight-scale", type=float, default=1.0)
    parser.add_argument(
        "--hard-negative-checkpoint",
        help=(
            "Optional frozen checkpoint used to mine high-fall-probability "
            "non-fall windows from the training split only"
        ),
    )
    parser.add_argument(
        "--hard-negative-threshold",
        type=float,
        default=0.15,
    )
    parser.add_argument(
        "--hard-negative-copies",
        type=int,
        default=0,
        help="Additional copies of each selected hard-negative training window",
    )
    parser.add_argument(
        "--hard-negative-max-samples",
        type=int,
        default=30000,
    )
    parser.add_argument(
        "--pooling",
        choices=("mean", "last", "mean_max"),
        default="mean_max",
        help=(
            "Temporal aggregation before classification. 'mean_max' preserves "
            "both full-window context and short motion peaks."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="42,52,62")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--minimum-fall-recall", type=float, default=0.90)
    parser.add_argument("--minimum-fall-precision", type=float, default=0.0)
    parser.add_argument(
        "--selection-beta",
        type=float,
        default=1.0,
        help="F-beta used to select recall-oriented checkpoints",
    )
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


class ClassBalancedFocalLoss(nn.Module):
    def __init__(
        self,
        *,
        gamma: float = 1.5,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError("focal gamma must be non-negative")
        self.gamma = float(gamma)
        if weight is None:
            self.register_buffer("weight", None)
        else:
            self.register_buffer("weight", weight.detach().clone())

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=1)
        target_log_probabilities = log_probabilities.gather(
            1,
            targets.unsqueeze(1),
        ).squeeze(1)
        probabilities = target_log_probabilities.exp()
        losses = -((1.0 - probabilities) ** self.gamma)
        losses = losses * target_log_probabilities
        if self.weight is not None:
            sample_weights = self.weight.gather(0, targets)
            losses = losses * sample_weights
            return losses.sum() / sample_weights.sum().clamp_min(1e-12)
        return losses.mean()


def _class_weights(
    counts: np.ndarray,
    *,
    mode: str,
    effective_beta: float,
    cap: float,
    fall_index: int,
    fall_scale: float,
) -> np.ndarray:
    if cap <= 0.0:
        raise ValueError("class-weight-cap must be positive")
    if fall_scale <= 0.0:
        raise ValueError("fall-weight-scale must be positive")
    values = np.asarray(counts, dtype=np.float64)
    if np.any(values <= 0.0):
        raise ValueError("class counts must all be positive")
    if mode == "effective":
        if not 0.0 < effective_beta < 1.0:
            raise ValueError("effective-beta must be between 0 and 1")
        weights = (1.0 - effective_beta) / (
            1.0 - np.power(effective_beta, values)
        )
        weights *= len(weights) / np.sum(weights)
    elif mode == "inverse":
        weights = np.sum(values) / (values * len(values))
    else:
        raise ValueError(f"Unsupported class weighting: {mode}")
    weights[fall_index] *= fall_scale
    return np.clip(weights, 0.25, cap).astype(np.float32)


def _f_beta(precision: float, recall: float, beta: float) -> float:
    if beta <= 0.0:
        raise ValueError("selection-beta must be positive")
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    if denominator <= 0.0:
        return 0.0
    return (1.0 + beta_squared) * precision * recall / denominator


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _checkpoint_probabilities(
    checkpoint_path: str | Path,
    features: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, list[str]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    labels = list(checkpoint["labels"])
    settings = checkpoint["model_config"]
    model = LightweightTCN(
        input_features=int(settings["input_features"]),
        channels=int(settings["channels"]),
        classes=len(labels),
        dropout=float(settings["dropout"]),
        pooling=str(settings.get("pooling", "mean")),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), 1024):
            values = (
                features[start : start + 1024] - mean
            ) / np.maximum(std, 1e-6)
            tensor = torch.from_numpy(values).to(device)
            probabilities.append(
                torch.softmax(model(tensor), dim=1).cpu().numpy()
            )
    return np.concatenate(probabilities), labels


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
    minimum_precision: float,
    beta: float,
) -> tuple[float, ...]:
    per_class = report["per_class"]
    fall = per_class.get("fall", {})
    precision = float(fall.get("precision", 0.0))
    recall = float(fall.get("recall", 0.0))
    fall_f1 = float(fall.get("f1", 0.0))
    fall_f_beta = _f_beta(precision, recall, beta)
    macro_f1 = float(report["macro_f1"])
    constraint_met = (
        recall >= minimum_recall and precision >= minimum_precision
    )
    return (
        float(constraint_met),
        fall_f_beta,
        recall,
        precision,
        macro_f1,
        fall_f1,
        -validation_loss,
    )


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
    if args.focal_gamma < 0.0:
        raise ValueError("focal-gamma must be non-negative")
    if not 0.0 <= args.minimum_fall_precision <= 1.0:
        raise ValueError("minimum-fall-precision must be in [0, 1]")
    if args.selection_beta <= 0.0:
        raise ValueError("selection-beta must be positive")
    if not 0.0 <= args.hard_negative_threshold <= 1.0:
        raise ValueError("hard-negative-threshold must be in [0, 1]")
    if args.hard_negative_copies < 0:
        raise ValueError("hard-negative-copies cannot be negative")
    if args.hard_negative_max_samples < 1:
        raise ValueError("hard-negative-max-samples must be positive")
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
    base_train_indices = train_indices.copy()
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

    hard_negative_indices = np.empty((0,), dtype=np.int64)
    hard_negative_summary: dict[str, object] = {
        "enabled": False,
        "selected": 0,
        "copies": 0,
    }
    if args.hard_negative_checkpoint and args.hard_negative_copies > 0:
        mining_probabilities, mining_labels = _checkpoint_probabilities(
            args.hard_negative_checkpoint,
            features,
            device,
        )
        if "fall" not in mining_labels:
            raise ValueError(
                "Hard-negative checkpoint does not contain the fall label"
            )
        mining_fall_index = mining_labels.index("fall")
        candidates = np.flatnonzero(
            train_mask
            & (text_labels != "fall")
            & (
                mining_probabilities[:, mining_fall_index]
                >= args.hard_negative_threshold
            )
        )
        if len(candidates) > args.hard_negative_max_samples:
            scores = mining_probabilities[candidates, mining_fall_index]
            selected = np.argpartition(
                scores,
                -args.hard_negative_max_samples,
            )[-args.hard_negative_max_samples :]
            candidates = candidates[selected]
        hard_negative_indices = candidates.astype(np.int64, copy=False)
        hard_negative_summary = {
            "enabled": True,
            "checkpoint": str(
                Path(args.hard_negative_checkpoint).resolve()
            ),
            "threshold": args.hard_negative_threshold,
            "selected": int(len(hard_negative_indices)),
            "copies": args.hard_negative_copies,
            "label_counts": {
                label: int(
                    np.count_nonzero(
                        text_labels[hard_negative_indices] == label
                    )
                )
                for label in label_names
                if label != "fall"
            },
        }
        if len(hard_negative_indices):
            train_indices = np.concatenate(
                [
                    train_indices,
                    np.tile(
                        hard_negative_indices,
                        args.hard_negative_copies,
                    ),
                ]
            )

    feature_mean = features[base_train_indices].mean(axis=(0, 1))
    feature_std = features[base_train_indices].std(axis=(0, 1))
    normalized = (features - feature_mean) / np.maximum(feature_std, 1e-6)

    counts = np.bincount(
        targets[train_indices],
        minlength=len(label_names),
    ).astype(np.float32)
    weights = _class_weights(
        counts,
        mode=args.class_weighting,
        effective_beta=args.effective_beta,
        cap=args.class_weight_cap,
        fall_index=label_to_index["fall"],
        fall_scale=args.fall_weight_scale,
    )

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
            pooling=args.pooling,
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
        loss_weights = torch.from_numpy(weights).to(device)
        if args.loss == "focal":
            loss_function = ClassBalancedFocalLoss(
                gamma=args.focal_gamma,
                weight=loss_weights,
            )
        else:
            loss_function = nn.CrossEntropyLoss(weight=loss_weights)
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
                args.minimum_fall_precision,
                args.selection_beta,
            )
            fall_metrics = report["per_class"].get("fall", {})
            row = {
                "epoch": epoch,
                "train_loss": average_loss,
                "validation_loss": validation_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "macro_f1": report["macro_f1"],
                "fall": fall_metrics,
                "fall_f_beta": _f_beta(
                    float(fall_metrics.get("precision", 0.0)),
                    float(fall_metrics.get("recall", 0.0)),
                    args.selection_beta,
                ),
                "selection_beta": args.selection_beta,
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
                            "pooling": args.pooling,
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
                            "minimum_fall_precision": (
                                args.minimum_fall_precision
                            ),
                            "selection_beta": args.selection_beta,
                            "loss": args.loss,
                            "focal_gamma": args.focal_gamma,
                            "class_weighting": args.class_weighting,
                            "effective_beta": args.effective_beta,
                            "class_weight_cap": args.class_weight_cap,
                            "fall_weight_scale": args.fall_weight_scale,
                            "hard_negative_mining": hard_negative_summary,
                            "original_only": args.original_only,
                        },
                        "data_summary": {
                            "dataset_version": dataset_version,
                            "train_samples": int(len(train_indices)),
                            "base_train_samples": int(
                                len(base_train_indices)
                            ),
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
