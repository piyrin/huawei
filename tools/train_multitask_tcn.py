from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fall_detector.dataset import LABELS
from fall_detector.metrics import binary_metrics, classification_report
from fall_detector.temporal.tcn import (
    LightweightTCN,
    MultiTaskTCN,
    MultiTaskTCNV3,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a source-balanced multi-task TCN v3 with action, event, "
            "landing and bend heads."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument(
        "--formal-checkpoint",
        default="models/temporal/tcn.pt",
        help=(
            "Protected production checkpoint. Training refuses to write here; "
            "use promote_tcn_candidate.py after every hard gate passes."
        ),
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, choices=(48, 64), default=64)
    parser.add_argument(
        "--dropout",
        type=float,
        choices=(0.15, 0.25),
        default=0.15,
    )
    parser.add_argument(
        "--pooling",
        choices=("mean", "last", "mean_max"),
        default="mean_max",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="42,52,62")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--minimum-event-recall", type=float, default=0.80)
    parser.add_argument("--minimum-event-precision", type=float, default=0.50)
    parser.add_argument("--minimum-event-f1", type=float, default=0.60)
    parser.add_argument("--minimum-bend-f1", type=float, default=0.50)
    parser.add_argument("--minimum-sit-f1", type=float, default=0.80)
    parser.add_argument("--minimum-lie-f1", type=float, default=0.70)
    parser.add_argument("--action-loss-weight", type=float, default=1.0)
    parser.add_argument("--event-loss-weight", type=float, default=1.5)
    parser.add_argument(
        "--landing-loss-weight",
        "--lying-loss-weight",
        dest="landing_loss_weight",
        type=float,
        default=0.5,
    )
    parser.add_argument("--bend-loss-weight", type=float, default=0.5)
    parser.add_argument("--domain-dro-weight", type=float, default=0.25)
    parser.add_argument("--event-positive-gamma", type=float, default=0.0)
    parser.add_argument("--event-negative-gamma", type=float, default=4.0)
    parser.add_argument(
        "--source-balanced",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--hard-negative-checkpoint")
    parser.add_argument("--hard-negative-threshold", type=float, default=0.25)
    parser.add_argument("--hard-negative-boost", type=float, default=2.0)
    parser.add_argument("--hard-negatives-per-source", type=int, default=4)
    parser.add_argument("--validation-variant", default="original")
    parser.add_argument(
        "--allow-legacy-endpoint-events",
        action="store_true",
        help=(
            "Explicitly derive event/landing targets from endpoint labels for "
            "a schema-v1 dataset. Never use this for new model selection."
        ),
    )
    return parser


class AsymmetricBinaryFocalLoss(nn.Module):
    def __init__(
        self,
        *,
        positive_gamma: float = 0.0,
        negative_gamma: float = 4.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if positive_gamma < 0.0 or negative_gamma < 0.0:
            raise ValueError("Focal gamma values must be non-negative")
        self.positive_gamma = float(positive_gamma)
        self.negative_gamma = float(negative_gamma)
        if reduction not in {"mean", "none"}:
            raise ValueError("reduction must be 'mean' or 'none'")
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        targets = targets.to(dtype=logits.dtype)
        probabilities = torch.sigmoid(logits)
        positive = -targets * torch.pow(
            1.0 - probabilities,
            self.positive_gamma,
        ) * F.logsigmoid(logits)
        negative = -(1.0 - targets) * torch.pow(
            probabilities,
            self.negative_gamma,
        ) * F.logsigmoid(-logits)
        losses = positive + negative
        return losses.mean() if self.reduction == "mean" else losses


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _domain(value: str) -> str:
    return value.strip().lower().split(":", 1)[0] or "unknown"


def _class_weights(targets: np.ndarray, classes: int) -> np.ndarray:
    counts = np.bincount(targets, minlength=classes).astype(np.float64)
    if np.any(counts <= 0):
        raise ValueError("Training split must contain every action class")
    weights = counts.sum() / (counts * classes)
    return np.clip(weights, 0.25, 4.0).astype(np.float32)


def _action_class_weight_tensor(
    class_weights: np.ndarray,
    *,
    source_balanced: bool,
    device: torch.device,
) -> torch.Tensor | None:
    """Avoid applying inverse-frequency correction twice.

    Source-and-class balanced sampling already equalizes the action labels seen
    by the optimizer. Reusing inverse-frequency CE weights in that mode
    over-amplifies rare bend/fall samples and increases their false positives.
    """

    if source_balanced:
        return None
    return torch.from_numpy(class_weights).to(device)


def _load_model(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, bool]:
    labels = list(checkpoint["labels"])
    settings = checkpoint["model_config"]
    architecture = str(
        settings.get(
            "architecture",
            checkpoint.get("checkpoint_schema", "single_task"),
        )
    )
    multitask = architecture in {
        "multitask_tcn",
        "multitask_tcn_v2",
        "multitask_tcn_v3",
    }
    if architecture == "multitask_tcn_v3":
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
    model.to(device).eval()
    return model, multitask


def _event_probabilities(
    checkpoint_path: str | Path,
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model, multitask = _load_model(checkpoint, device)
    labels = list(checkpoint["labels"])
    fall_index = labels.index("fall")
    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    values = (features - mean) / np.maximum(std, 1e-6)
    output: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(values), 1024):
            batch = torch.from_numpy(values[start : start + 1024]).to(device)
            predictions = model(batch)
            if isinstance(model, MultiTaskTCNV3):
                output.append(
                    torch.sigmoid(predictions[1]).cpu().numpy()
                )
            elif multitask:
                output.append(
                    torch.sigmoid(predictions[1]).cpu().numpy()
                )
            else:
                output.append(
                    torch.softmax(predictions, dim=1)[:, fall_index]
                    .cpu()
                    .numpy()
                )
    return np.concatenate(output)


def _best_binary_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    minimum_recall: float,
) -> tuple[float, dict[str, float | int]]:
    best: tuple[tuple[float, ...], float, dict[str, float | int]] | None = None
    for threshold in np.linspace(0.05, 0.90, 86):
        metrics = binary_metrics(targets, probabilities >= threshold)
        recall = float(metrics["recall"])
        score = (
            float(recall >= minimum_recall),
            float(metrics["f1"]) if recall >= minimum_recall else recall,
            float(metrics["precision"]),
        )
        if best is None or score > best[0]:
            best = (score, float(threshold), metrics)
    assert best is not None
    return best[1], best[2]


def _validation_report(
    action_targets: np.ndarray,
    action_probabilities: np.ndarray,
    event_targets: np.ndarray,
    event_probabilities: np.ndarray,
    landing_targets: np.ndarray,
    landing_probabilities: np.ndarray,
    labels: list[str],
    datasets: np.ndarray,
    minimum_recall: float,
) -> dict[str, Any]:
    action_predictions = action_probabilities.argmax(axis=1)
    threshold, event = _best_binary_metrics(
        event_targets,
        event_probabilities,
        minimum_recall,
    )
    report: dict[str, Any] = {
        "classification": classification_report(
            action_targets,
            action_predictions,
            labels,
        ),
        "event_threshold": threshold,
        "event": event,
        "landing": binary_metrics(
            landing_targets,
            landing_probabilities >= 0.5,
        ),
        "domains": {},
    }
    for domain in sorted({_domain(value) for value in datasets}):
        selector = np.asarray(
            [_domain(value) == domain for value in datasets],
            dtype=bool,
        )
        domain_event = binary_metrics(
            event_targets[selector],
            event_probabilities[selector] >= threshold,
        )
        report["domains"][domain] = {
            "samples": int(np.count_nonzero(selector)),
            "classification": classification_report(
                action_targets[selector],
                action_predictions[selector],
                labels,
            ),
            "event": domain_event,
        }
    return report


def _selection_score(
    report: dict[str, Any],
    validation_loss: float,
    *,
    minimum_recall: float,
    minimum_precision: float,
    minimum_event_f1: float,
    minimum_bend_f1: float,
    minimum_sit_f1: float,
    minimum_lie_f1: float,
) -> tuple[float, ...]:
    event = report["event"]
    bend = report["classification"]["per_class"].get("bend", {})
    sit = report["classification"]["per_class"].get("sit", {})
    lie = report["classification"]["per_class"].get("lie", {})
    domain_f1_values = [
        float(item["event"]["f1"])
        for item in report["domains"].values()
        if int(item["event"]["true_positive"])
        + int(item["event"]["false_negative"])
        > 0
    ]
    worst_domain_f1 = min(domain_f1_values, default=0.0)
    recall = float(event["recall"])
    precision = float(event["precision"])
    event_f1 = float(event["f1"])
    bend_f1 = float(bend.get("f1", 0.0))
    sit_f1 = float(sit.get("f1", 0.0))
    lie_f1 = float(lie.get("f1", 0.0))
    constraint_met = (
        recall >= minimum_recall
        and precision >= minimum_precision
        and event_f1 >= minimum_event_f1
        and bend_f1 >= minimum_bend_f1
        and sit_f1 >= minimum_sit_f1
        and lie_f1 >= minimum_lie_f1
    )
    return (
        float(constraint_met),
        worst_domain_f1,
        event_f1,
        bend_f1,
        sit_f1,
        lie_f1,
        float(report["classification"]["macro_f1"]),
        recall,
        precision,
        -validation_loss,
    )


def _evaluate(
    model: MultiTaskTCNV3,
    loader: DataLoader,
    device: torch.device,
    action_loss: nn.Module,
    event_loss: nn.Module,
    landing_loss: nn.Module,
    bend_loss: nn.Module,
    weights: tuple[float, float, float, float],
    labels: list[str],
    datasets: np.ndarray,
    minimum_recall: float,
) -> tuple[float, dict[str, Any]]:
    model.eval()
    loss_sum = 0.0
    action_probabilities: list[np.ndarray] = []
    event_probabilities: list[np.ndarray] = []
    landing_probabilities: list[np.ndarray] = []
    action_targets: list[np.ndarray] = []
    event_targets: list[np.ndarray] = []
    landing_targets: list[np.ndarray] = []
    with torch.inference_mode():
        for features, action, event, landing, bend, _domain_id in loader:
            features = features.to(device)
            action = action.to(device)
            event = event.to(device)
            landing = landing.to(device)
            bend = bend.to(device)
            (
                action_logits,
                event_logits,
                landing_logits,
                bend_logits,
            ) = model(features)
            loss_vector = (
                weights[0] * action_loss(action_logits, action)
                + weights[1] * event_loss(event_logits, event)
                + weights[2] * landing_loss(landing_logits, landing)
                + weights[3] * bend_loss(bend_logits, bend)
            )
            loss_sum += float(loss_vector.sum().item())
            action_probabilities.append(
                torch.softmax(action_logits, dim=1).cpu().numpy()
            )
            event_probabilities.append(
                torch.sigmoid(event_logits).cpu().numpy()
            )
            landing_probabilities.append(
                torch.sigmoid(landing_logits).cpu().numpy()
            )
            action_targets.append(action.cpu().numpy())
            event_targets.append(event.cpu().numpy().astype(bool))
            landing_targets.append(landing.cpu().numpy().astype(bool))
    action_values = np.concatenate(action_targets)
    report = _validation_report(
        action_values,
        np.concatenate(action_probabilities),
        np.concatenate(event_targets),
        np.concatenate(event_probabilities),
        np.concatenate(landing_targets),
        np.concatenate(landing_probabilities),
        labels,
        datasets,
        minimum_recall,
    )
    return loss_sum / max(1, len(action_values)), report


def main() -> int:
    args = build_parser().parse_args()
    if Path(args.output).resolve() == Path(args.formal_checkpoint).resolve():
        raise RuntimeError(
            "Refusing to overwrite the formal checkpoint during training. "
            "Write a candidate path and promote it only after final gates pass."
        )
    for name in (
        "action_loss_weight",
        "event_loss_weight",
        "landing_loss_weight",
        "bend_loss_weight",
        "hard_negative_boost",
    ):
        if float(getattr(args, name)) <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.hard_negative_threshold <= 1.0:
        raise ValueError("hard-negative-threshold must be in [0, 1]")
    if not 0.0 <= args.domain_dro_weight <= 1.0:
        raise ValueError("domain-dro-weight must be in [0, 1]")
    if args.hard_negatives_per_source < 1:
        raise ValueError("hard-negatives-per-source must be positive")
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    device = _resolve_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    dataset_path = Path(args.dataset)
    with np.load(dataset_path, allow_pickle=False) as payload:
        schema_version = (
            int(payload["schema_version"].item())
            if "schema_version" in payload
            else 1
        )
        features = payload["features"].astype(np.float32)
        text_labels = payload["labels"].astype(str)
        splits = np.char.lower(payload["splits"].astype(str))
        variants = payload["variants"].astype(str)
        augmented = payload["is_augmented"].astype(bool)
        datasets = payload["datasets"].astype(str)
        sources = (
            payload["base_sources"].astype(str)
            if "base_sources" in payload
            else payload["sources"].astype(str)
        )
        if schema_version >= 2:
            event_targets = payload["event_targets"].astype(np.float32)
            landing_targets = payload["landing_targets"].astype(np.float32)
        elif args.allow_legacy_endpoint_events:
            event_targets = (text_labels == "fall").astype(np.float32)
            landing_targets = np.isin(
                text_labels,
                np.asarray(["lie", "fallen"]),
            ).astype(np.float32)
        else:
            raise RuntimeError(
                "Sequence schema v2 is required. Rebuild the dataset or pass "
                "--allow-legacy-endpoint-events for a historical diagnostic."
            )
    if np.any(splits == "test"):
        raise RuntimeError(
            "Training datasets must physically exclude the test split"
        )
    unknown = sorted(set(text_labels) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown canonical labels: {unknown}")
    labels = [label for label in LABELS if label in set(text_labels)]
    label_to_index = {label: index for index, label in enumerate(labels)}
    action_targets = np.asarray(
        [label_to_index[label] for label in text_labels],
        dtype=np.int64,
    )
    bend_targets = (text_labels == "bend").astype(np.float32)
    domain_names = sorted({_domain(value) for value in datasets})
    domain_to_index = {
        domain: index for index, domain in enumerate(domain_names)
    }
    domain_targets = np.asarray(
        [domain_to_index[_domain(value)] for value in datasets],
        dtype=np.int64,
    )

    train_indices = np.flatnonzero(splits == "train")
    validation_mask = splits == "val"
    if np.any(validation_mask & (variants == args.validation_variant)):
        validation_mask &= variants == args.validation_variant
    validation_mask &= ~augmented
    validation_indices = np.flatnonzero(validation_mask)
    if not len(train_indices) or not len(validation_indices):
        raise RuntimeError("Dataset requires non-empty train and val splits")
    for label, index in label_to_index.items():
        if not np.any(action_targets[train_indices] == index):
            raise RuntimeError(f"Training split is missing class: {label}")

    feature_mean = features[train_indices].mean(axis=(0, 1))
    feature_std = features[train_indices].std(axis=(0, 1))
    normalized = (features - feature_mean) / np.maximum(feature_std, 1e-6)
    class_weights = _class_weights(
        action_targets[train_indices],
        len(labels),
    )

    group_counts = Counter(
        (
            _domain(datasets[index]),
            text_labels[index],
        )
        for index in train_indices
    )
    sample_weights = np.ones((len(train_indices),), dtype=np.float64)
    if args.source_balanced:
        sample_weights = np.asarray(
            [
                1.0
                / group_counts[
                    (_domain(datasets[index]), text_labels[index])
                ]
                for index in train_indices
            ],
            dtype=np.float64,
        )

    hard_negative_summary: dict[str, Any] = {
        "enabled": False,
        "selected": 0,
    }
    if args.hard_negative_checkpoint:
        probabilities = _event_probabilities(
            args.hard_negative_checkpoint,
            features,
            device,
        )
        eligible = (
            (event_targets[train_indices] == 0)
            & (
                probabilities[train_indices]
                >= args.hard_negative_threshold
            )
        )
        selected = np.zeros((len(train_indices),), dtype=bool)
        local_sources = sources[train_indices]
        local_probabilities = probabilities[train_indices]
        for source in sorted(set(local_sources[eligible].tolist())):
            candidates = np.flatnonzero(eligible & (local_sources == source))
            ranked = candidates[
                np.argsort(local_probabilities[candidates])[::-1]
            ]
            selected[ranked[: args.hard_negatives_per_source]] = True
        sample_weights[selected] *= args.hard_negative_boost
        hard_negative_summary = {
            "enabled": True,
            "checkpoint": str(
                Path(args.hard_negative_checkpoint).resolve()
            ),
            "threshold": args.hard_negative_threshold,
            "boost": args.hard_negative_boost,
            "maximum_per_source": args.hard_negatives_per_source,
            "selected": int(np.count_nonzero(selected)),
        }

    def dataset_for(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(normalized[indices]),
            torch.from_numpy(action_targets[indices]),
            torch.from_numpy(event_targets[indices]),
            torch.from_numpy(landing_targets[indices]),
            torch.from_numpy(bend_targets[indices]),
            torch.from_numpy(domain_targets[indices]),
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    best_overall: tuple[tuple[float, ...], Path] | None = None
    loss_weights = (
        args.action_loss_weight,
        args.event_loss_weight,
        args.landing_loss_weight,
        args.bend_loss_weight,
    )

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        generator = torch.Generator().manual_seed(seed)
        sampler = (
            WeightedRandomSampler(
                torch.from_numpy(sample_weights),
                num_samples=len(train_indices),
                replacement=True,
                generator=generator,
            )
            if args.source_balanced or args.hard_negative_checkpoint
            else None
        )
        train_loader = DataLoader(
            dataset_for(train_indices),
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            generator=generator,
        )
        validation_loader = DataLoader(
            dataset_for(validation_indices),
            batch_size=args.batch_size,
            shuffle=False,
        )
        model = MultiTaskTCNV3(
            input_features=features.shape[-1],
            channels=args.channels,
            classes=len(labels),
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
        action_class_weights = _action_class_weight_tensor(
            class_weights,
            source_balanced=args.source_balanced,
            device=device,
        )
        action_loss = nn.CrossEntropyLoss(
            weight=action_class_weights,
            reduction="none",
        )
        event_loss = AsymmetricBinaryFocalLoss(
            positive_gamma=args.event_positive_gamma,
            negative_gamma=args.event_negative_gamma,
            reduction="none",
        )
        landing_loss = nn.BCEWithLogitsLoss(reduction="none")
        bend_loss = nn.BCEWithLogitsLoss(reduction="none")
        seed_path = output.with_name(
            f"{output.stem}_seed{seed}{output.suffix}"
        )
        best_score: tuple[float, ...] | None = None
        best_epoch = 0
        stale = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss_sum = 0.0
            for (
                batch_features,
                action,
                event,
                landing,
                bend,
                domain_id,
            ) in train_loader:
                batch_features = batch_features.to(device)
                action = action.to(device)
                event = event.to(device)
                landing = landing.to(device)
                bend = bend.to(device)
                domain_id = domain_id.to(device)
                optimizer.zero_grad(set_to_none=True)
                (
                    action_logits,
                    event_logits,
                    landing_logits,
                    bend_logits,
                ) = model(batch_features)
                loss_vector = (
                    loss_weights[0] * action_loss(action_logits, action)
                    + loss_weights[1] * event_loss(event_logits, event)
                    + loss_weights[2]
                    * landing_loss(landing_logits, landing)
                    + loss_weights[3] * bend_loss(bend_logits, bend)
                )
                mean_loss = loss_vector.mean()
                domain_losses = [
                    loss_vector[domain_id == value].mean()
                    for value in torch.unique(domain_id)
                ]
                worst_domain_loss = torch.stack(domain_losses).amax()
                loss = (
                    (1.0 - args.domain_dro_weight) * mean_loss
                    + args.domain_dro_weight * worst_domain_loss
                )
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(batch_features)
            scheduler.step()
            validation_loss, report = _evaluate(
                model,
                validation_loader,
                device,
                action_loss,
                event_loss,
                landing_loss,
                bend_loss,
                loss_weights,
                labels,
                datasets[validation_indices],
                args.minimum_event_recall,
            )
            score = _selection_score(
                report,
                validation_loss,
                minimum_recall=args.minimum_event_recall,
                minimum_precision=args.minimum_event_precision,
                minimum_event_f1=args.minimum_event_f1,
                minimum_bend_f1=args.minimum_bend_f1,
                minimum_sit_f1=args.minimum_sit_f1,
                minimum_lie_f1=args.minimum_lie_f1,
            )
            row = {
                "epoch": epoch,
                "train_loss": train_loss_sum / len(train_indices),
                "validation_loss": validation_loss,
                "event": report["event"],
                "bend": report["classification"]["per_class"].get(
                    "bend",
                    {},
                ),
                "worst_domain_event_f1": score[1],
                "selection_score": list(score),
            }
            history.append(row)
            print(
                f"seed={seed} epoch={epoch:03d} "
                f"event_f1={float(report['event']['f1']):.4f} "
                f"event_recall={float(report['event']['recall']):.4f} "
                f"event_precision={float(report['event']['precision']):.4f} "
                f"bend_f1={float(row['bend'].get('f1', 0.0)):.4f}",
                flush=True,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch
                stale = 0
                torch.save(
                    {
                        "checkpoint_schema": "multitask_tcn_v3",
                        "state_dict": model.state_dict(),
                        "labels": labels,
                        "label_mapping": label_to_index,
                        "feature_mean": feature_mean.tolist(),
                        "feature_std": feature_std.tolist(),
                        "model_config": {
                            "architecture": "multitask_tcn_v3",
                            "input_features": int(features.shape[-1]),
                            "channels": args.channels,
                            "dropout": args.dropout,
                            "pooling": "last_recent_max",
                            "recent_frames": 8,
                            "window_size": int(features.shape[1]),
                            "heads": [
                                "action",
                                "event",
                                "landing",
                                "bend",
                            ],
                        },
                        "training_config": {
                            "seed": seed,
                            "best_epoch": epoch,
                            "loss_weights": list(loss_weights),
                            "event_positive_gamma": (
                                args.event_positive_gamma
                            ),
                            "event_negative_gamma": (
                                args.event_negative_gamma
                            ),
                            "domain_dro_weight": args.domain_dro_weight,
                            "source_balanced": args.source_balanced,
                            "action_ce_weighting": (
                                "uniform_when_source_class_balanced"
                                if args.source_balanced
                                else "inverse_frequency"
                            ),
                            "hard_negative_mining": hard_negative_summary,
                            "minimum_event_recall": (
                                args.minimum_event_recall
                            ),
                            "minimum_event_precision": (
                                args.minimum_event_precision
                            ),
                            "minimum_event_f1": args.minimum_event_f1,
                            "minimum_bend_f1": args.minimum_bend_f1,
                            "minimum_sit_f1": args.minimum_sit_f1,
                            "minimum_lie_f1": args.minimum_lie_f1,
                        },
                        "data_summary": {
                            "sequence_schema_version": schema_version,
                            "dataset": str(dataset_path.resolve()),
                            "dataset_sha256": _sha256(dataset_path),
                            "train_samples": int(len(train_indices)),
                            "validation_samples": int(
                                len(validation_indices)
                            ),
                            "train_sources": int(
                                len(set(sources[train_indices].tolist()))
                            ),
                            "validation_sources": int(
                                len(
                                    set(
                                        sources[
                                            validation_indices
                                        ].tolist()
                                    )
                                )
                            ),
                            "source_label_groups": {
                                f"{domain}:{label}": count
                                for (domain, label), count in sorted(
                                    group_counts.items()
                                )
                            },
                        },
                        "validation_report": report,
                        "selection_score": list(score),
                    },
                    seed_path,
                )
            else:
                stale += 1
                if stale >= args.patience:
                    break
        runs.append(
            {
                "seed": seed,
                "checkpoint": str(seed_path.resolve()),
                "best_epoch": best_epoch,
                "selection_score": list(best_score or ()),
                "history": history,
            }
        )
        if best_score is not None and (
            best_overall is None or best_score > best_overall[0]
        ):
            best_overall = (best_score, seed_path)

    if best_overall is None:
        raise RuntimeError("Training did not produce a checkpoint")
    shutil.copyfile(best_overall[1], output)
    selected = torch.load(output, map_location="cpu", weights_only=True)
    summary = {
        "schema_version": 2,
        "selected_checkpoint": str(output.resolve()),
        "selected_seed_checkpoint": str(best_overall[1].resolve()),
        "selected_seed": selected["training_config"]["seed"],
        "selected_validation_report": selected["validation_report"],
        "selection_score": selected["selection_score"],
        "model_config": selected["model_config"],
        "parameters": int(
            sum(value.numel() for value in selected["state_dict"].values())
        ),
        "dataset": {
            "path": str(dataset_path.resolve()),
            "bytes": dataset_path.stat().st_size,
            "sha256": _sha256(dataset_path),
        },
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
