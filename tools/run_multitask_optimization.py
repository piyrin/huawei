from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Candidate:
    name: str
    feature_dim: int
    channels: int
    dropout: float
    event_positive_gamma: float
    event_negative_gamma: float
    event_loss_weight: float
    bend_loss_weight: float


CANDIDATES = tuple(
    Candidate(
        name=(
            f"v3_f{feature_dim}_c{channels}_"
            f"d{str(dropout).replace('.', '')}_{profile[0]}"
        ),
        feature_dim=feature_dim,
        channels=channels,
        dropout=dropout,
        event_positive_gamma=profile[1],
        event_negative_gamma=profile[2],
        event_loss_weight=profile[3],
        bend_loss_weight=profile[4],
    )
    for feature_dim in (60, 68)
    for channels in (48, 64)
    for dropout in (0.15, 0.25)
    for profile in (
        ("balanced", 1.0, 1.0, 1.0, 0.5),
        ("moderate", 2.0, 2.0, 1.5, 0.5),
        ("bend", 2.0, 2.0, 1.5, 1.0),
    )
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validation-only grid search for the 60/68-feature multi-task "
            "TCN. Test splits are not read by this orchestrator."
        )
    )
    parser.add_argument(
        "--dataset-60",
        default="data/features/cross_domain_dev_v2_60.npz",
    )
    parser.add_argument(
        "--dataset-68",
        help="Sequence NPZ with the optional motion/contour feature branch",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/multitask_optimization",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "screen", "final"),
        default="all",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--screen-epochs", type=int, default=40)
    parser.add_argument("--final-epochs", type=int, default=80)
    parser.add_argument("--hard-negative-checkpoint")
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _feature_dim(path: Path) -> int:
    with np.load(path, allow_pickle=False) as payload:
        features = payload["features"]
        if features.ndim != 3:
            raise ValueError(f"Expected [samples,time,features] in {path}")
        return int(features.shape[-1])


def _candidate_dataset(
    candidate: Candidate,
    dataset_60: str,
    dataset_68: str | None,
) -> Path | None:
    value = dataset_60 if candidate.feature_dim == 60 else dataset_68
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        return None
    actual = _feature_dim(path)
    if actual != candidate.feature_dim:
        raise ValueError(
            f"{path} has {actual} features, expected {candidate.feature_dim}"
        )
    return path


def _train(
    candidate: Candidate,
    *,
    dataset: Path,
    output_dir: Path,
    stage: str,
    device: str,
    resume: bool,
    epochs: int,
    hard_negative_checkpoint: str | None,
) -> Path:
    directory = output_dir / stage / candidate.name
    checkpoint = directory / "model.pt"
    history = directory / "history.json"
    if resume and checkpoint.is_file() and history.is_file():
        print(f"resume: {stage}/{candidate.name}", flush=True)
        return history
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "tools/train_multitask_tcn.py",
        "--dataset",
        str(dataset),
        "--output",
        str(checkpoint),
        "--history",
        str(history),
        "--epochs",
        str(epochs),
        "--patience",
        "6" if stage == "screen" else "10",
        "--batch-size",
        "256" if stage == "screen" else "128",
        "--channels",
        str(candidate.channels),
        "--dropout",
        str(candidate.dropout),
        "--pooling",
        "mean_max",
        "--seeds",
        "52" if stage == "screen" else "42,52,62",
        "--device",
        device,
        "--minimum-event-recall",
        "0.80",
        "--minimum-event-precision",
        "0.50",
        "--minimum-event-f1",
        "0.60",
        "--minimum-bend-f1",
        "0.50",
        "--minimum-sit-f1",
        "0.80",
        "--minimum-lie-f1",
        "0.70",
        "--action-loss-weight",
        "1.0",
        "--event-loss-weight",
        str(candidate.event_loss_weight),
        "--landing-loss-weight",
        "0.5",
        "--bend-loss-weight",
        str(candidate.bend_loss_weight),
        "--event-positive-gamma",
        str(candidate.event_positive_gamma),
        "--event-negative-gamma",
        str(candidate.event_negative_gamma),
        "--domain-dro-weight",
        "0.25",
    ]
    if hard_negative_checkpoint:
        command.extend(
            [
                "--hard-negative-checkpoint",
                hard_negative_checkpoint,
                "--hard-negative-threshold",
                "0.25",
                "--hard-negative-boost",
                "2.0",
            ]
        )
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return history


def _report_row(
    candidate: Candidate,
    history: Path,
    *,
    stage: str,
    dataset: Path,
) -> dict[str, Any]:
    summary = _read_json(history)
    report = summary["selected_validation_report"]
    per_class = report["classification"]["per_class"]
    event = report["event"]
    score = [float(value) for value in summary["selection_score"]]
    return {
        "stage": stage,
        "candidate": asdict(candidate),
        "dataset": str(dataset.resolve()),
        "checkpoint": summary["selected_checkpoint"],
        "parameters": int(summary["parameters"]),
        "event": {
            name: event[name]
            for name in ("precision", "recall", "f1")
        },
        "bend_f1": float(per_class.get("bend", {}).get("f1", 0.0)),
        "sit_f1": float(per_class.get("sit", {}).get("f1", 0.0)),
        "lie_f1": float(per_class.get("lie", {}).get("f1", 0.0)),
        "macro_f1": float(report["classification"]["macro_f1"]),
        "worst_domain_event_f1": score[1],
        "all_validation_gates_passed": bool(score[0]),
        "selection_score": score,
    }


def _rank_key(row: dict[str, Any]) -> tuple[float, ...]:
    return tuple(float(value) for value in row["selection_score"])


def main() -> int:
    args = build_parser().parse_args()
    if args.top_k < 1:
        raise ValueError("top-k must be positive")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    available: list[tuple[Candidate, Path]] = []
    skipped: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        dataset = _candidate_dataset(
            candidate,
            args.dataset_60,
            args.dataset_68,
        )
        if dataset is None:
            skipped.append(
                {
                    "candidate": asdict(candidate),
                    "reason": "matching_feature_dataset_unavailable",
                }
            )
        else:
            available.append((candidate, dataset))
    if not available:
        raise RuntimeError("No matching 60- or 68-feature dataset is available")

    screen_path = output_dir / "screen_summary.json"
    if args.stage in {"all", "screen"}:
        screen: list[dict[str, Any]] = []
        for candidate, dataset in available:
            history = _train(
                candidate,
                dataset=dataset,
                output_dir=output_dir,
                stage="screen",
                device=args.device,
                resume=args.resume,
                epochs=args.screen_epochs,
                hard_negative_checkpoint=args.hard_negative_checkpoint,
            )
            screen.append(
                _report_row(
                    candidate,
                    history,
                    stage="screen",
                    dataset=dataset,
                )
            )
        screen.sort(key=_rank_key, reverse=True)
        screen_path.write_text(
            json.dumps(
                {"candidates": screen, "skipped": skipped},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        screen = _read_json(screen_path)["candidates"]

    if args.stage == "screen":
        print(f"Screen summary: {screen_path.resolve()}")
        return 0

    lookup = {
        candidate.name: (candidate, dataset)
        for candidate, dataset in available
    }
    finalists: list[dict[str, Any]] = []
    for row in screen[: min(args.top_k, len(screen))]:
        candidate, dataset = lookup[row["candidate"]["name"]]
        history = _train(
            candidate,
            dataset=dataset,
            output_dir=output_dir,
            stage="final",
            device=args.device,
            resume=args.resume,
            epochs=args.final_epochs,
            hard_negative_checkpoint=args.hard_negative_checkpoint,
        )
        finalists.append(
            _report_row(
                candidate,
                history,
                stage="final",
                dataset=dataset,
            )
        )
    finalists.sort(key=_rank_key, reverse=True)
    selected = finalists[0]
    final = {
        "schema_version": 1,
        "selection_scope": "train_and_validation_only",
        "test_split_accessed": False,
        "screening": screen,
        "skipped": skipped,
        "finalists": finalists,
        "selected": selected,
        "candidate_freeze_allowed": bool(
            selected["all_validation_gates_passed"]
        ),
        "promotion_allowed": False,
        "promotion_note": (
            "A selected candidate must still pass the frozen video-level "
            "event, difficult-ADL and external-test gates before promotion."
        ),
    }
    destination = output_dir / "optimization_summary.json"
    destination.write_text(
        json.dumps(final, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Optimization summary: {destination.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
