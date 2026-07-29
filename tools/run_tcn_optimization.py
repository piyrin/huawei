from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Candidate:
    name: str
    channels: int
    dropout: float
    loss: str
    class_weighting: str
    focal_gamma: float
    class_weight_cap: float
    fall_weight_scale: float


CANDIDATES = (
    Candidate(
        "ce_robust_c64",
        64,
        0.20,
        "cross_entropy",
        "inverse",
        1.5,
        4.0,
        1.0,
    ),
    Candidate(
        "focal_effective_c64",
        64,
        0.20,
        "focal",
        "effective",
        1.5,
        6.0,
        1.5,
    ),
    Candidate(
        "focal_inverse_c64",
        64,
        0.20,
        "focal",
        "inverse",
        1.5,
        6.0,
        1.5,
    ),
    Candidate(
        "focal_recall_c64",
        64,
        0.20,
        "focal",
        "effective",
        1.0,
        8.0,
        2.0,
    ),
    Candidate(
        "focal_effective_c96",
        96,
        0.25,
        "focal",
        "effective",
        1.5,
        6.0,
        1.5,
    ),
    Candidate(
        "focal_effective_c48",
        48,
        0.15,
        "focal",
        "effective",
        1.25,
        6.0,
        1.5,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-stage validation-only search for the lightweight TCN."
    )
    parser.add_argument(
        "--dataset",
        default="data/features/omnifall_sequences_robust.npz",
    )
    parser.add_argument(
        "--baseline-summary",
        default="outputs/formal/training_summary.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/model_optimization_v2/search",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage",
        choices=("all", "screen", "final"),
        default="all",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser


def _f_beta(precision: float, recall: float, beta: float = 2.0) -> float:
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    if denominator <= 0.0:
        return 0.0
    return (1.0 + beta_squared) * precision * recall / denominator


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _report_row(
    candidate: Candidate,
    history_path: Path,
    baseline_report: dict[str, Any],
    stage: str,
) -> dict[str, Any]:
    summary = _read_json(history_path)
    report = summary["selected_validation_report"]
    fall = report["per_class"]["fall"]
    baseline_fall = baseline_report["per_class"]["fall"]
    precision = float(fall["precision"])
    recall = float(fall["recall"])
    macro_f1 = float(report["macro_f1"])
    gates = {
        "recall_not_below_baseline": (
            recall >= float(baseline_fall["recall"])
        ),
        "precision_floor": (
            precision >= float(baseline_fall["precision"]) * 0.75
        ),
        "macro_f1_floor": (
            macro_f1 >= float(baseline_report["macro_f1"]) - 0.03
        ),
    }
    return {
        "stage": stage,
        "candidate": asdict(candidate),
        "checkpoint": summary["selected_checkpoint"],
        "selected_seed": summary["selected_seed"],
        "accuracy": report["accuracy"],
        "macro_f1": macro_f1,
        "fall_precision": precision,
        "fall_recall": recall,
        "fall_f1": float(fall["f1"]),
        "fall_f2": _f_beta(precision, recall),
        "gates": gates,
        "qualified": all(gates.values()),
    }


def _rank_key(row: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(row["qualified"]),
        float(row["fall_f2"]),
        float(row["fall_recall"]),
        float(row["macro_f1"]),
        float(row["fall_precision"]),
    )


def _train(
    candidate: Candidate,
    *,
    dataset: str,
    output_dir: Path,
    device: str,
    stage: str,
    resume: bool,
) -> Path:
    candidate_dir = output_dir / stage / candidate.name
    checkpoint = candidate_dir / "model.pt"
    history = candidate_dir / "history.json"
    if resume and checkpoint.is_file() and history.is_file():
        print(f"resume: {stage}/{candidate.name}", flush=True)
        return history
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if stage == "screen":
        epochs, patience, seeds, batch_size = 40, 6, "52", 256
    else:
        epochs, patience, seeds, batch_size = 80, 10, "42,52,62", 128
    command = [
        sys.executable,
        "tools/train_tcn.py",
        "--dataset",
        dataset,
        "--output",
        str(checkpoint),
        "--history",
        str(history),
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--batch-size",
        str(batch_size),
        "--channels",
        str(candidate.channels),
        "--dropout",
        str(candidate.dropout),
        "--pooling",
        "mean_max",
        "--seeds",
        seeds,
        "--device",
        device,
        "--minimum-fall-recall",
        "0.90",
        "--minimum-fall-precision",
        "0.30",
        "--selection-beta",
        "2.0",
        "--loss",
        candidate.loss,
        "--class-weighting",
        candidate.class_weighting,
        "--effective-beta",
        "0.9999",
        "--focal-gamma",
        str(candidate.focal_gamma),
        "--class-weight-cap",
        str(candidate.class_weight_cap),
        "--fall-weight-scale",
        str(candidate.fall_weight_scale),
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return history


def main() -> int:
    args = build_parser().parse_args()
    if args.top_k < 1 or args.top_k > len(CANDIDATES):
        raise ValueError("top-k must select between 1 and all candidates")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = _read_json(Path(args.baseline_summary))[
        "selected_validation_report"
    ]
    screen_rows: list[dict[str, Any]] = []
    screen_summary_path = output_dir / "screen_summary.json"
    if args.stage in {"all", "screen"}:
        for candidate in CANDIDATES:
            history = _train(
                candidate,
                dataset=args.dataset,
                output_dir=output_dir,
                device=args.device,
                stage="screen",
                resume=args.resume,
            )
            screen_rows.append(
                _report_row(candidate, history, baseline, "screen")
            )
        screen_rows.sort(key=_rank_key, reverse=True)
        screen_summary_path.write_text(
            json.dumps(screen_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        screen_rows = _read_json(screen_summary_path)

    if args.stage == "screen":
        print(json.dumps(screen_rows, ensure_ascii=False, indent=2))
        return 0

    candidate_lookup = {candidate.name: candidate for candidate in CANDIDATES}
    finalists = [
        candidate_lookup[row["candidate"]["name"]]
        for row in screen_rows[: args.top_k]
    ]
    final_rows: list[dict[str, Any]] = []
    for candidate in finalists:
        history = _train(
            candidate,
            dataset=args.dataset,
            output_dir=output_dir,
            device=args.device,
            stage="final",
            resume=args.resume,
        )
        final_rows.append(
            _report_row(candidate, history, baseline, "final")
        )
    final_rows.sort(key=_rank_key, reverse=True)
    summary = {
        "baseline_validation_report": baseline,
        "screening": screen_rows,
        "finalists": final_rows,
        "selected": final_rows[0],
        "selection_note": (
            "Selection uses validation metrics only. The fixed test split and "
            "Kaggle external weak-label domain are evaluated after selection."
        ),
    }
    final_summary_path = output_dir / "optimization_summary.json"
    final_summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
