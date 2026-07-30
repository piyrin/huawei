from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Atomically promote a multitask_tcn_v3 candidate only when the "
            "complete independent final-gate report passed."
        )
    )
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--formal-checkpoint",
        default="models/temporal/tcn.pt",
    )
    parser.add_argument("--final-gate", default="outputs/formal/final_gate.json")
    parser.add_argument(
        "--report",
        default="outputs/formal/promotion_report.json",
    )
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = build_parser().parse_args()
    candidate = Path(args.candidate).resolve()
    formal = Path(args.formal_checkpoint).resolve()
    final_gate_path = Path(args.final_gate).resolve()
    if candidate == formal:
        raise RuntimeError("Candidate and formal checkpoint must differ")
    gate = _load_json(final_gate_path)
    if gate.get("passed") is not True:
        raise RuntimeError(
            "Final gate did not pass; formal checkpoint was not modified"
        )
    failed = [
        name
        for name, result in gate.get("gates", {}).items()
        if result.get("passed") is not True
    ]
    if failed:
        raise RuntimeError(
            "Final-gate report is inconsistent; failed gates: "
            + ", ".join(failed)
        )
    metrics_evidence = gate.get("gates", {}).get(
        "event_f1_ge_0_60",
        {},
    ).get("evidence")
    if not metrics_evidence:
        raise RuntimeError("Final gate does not identify candidate metrics")
    metrics_path = Path(str(metrics_evidence)).resolve()
    metrics = _load_json(metrics_path)
    evaluated_checkpoint = Path(
        str(metrics.get("checkpoint", ""))
    ).resolve()
    if evaluated_checkpoint != candidate:
        raise RuntimeError(
            "Final-gate metrics were produced by a different checkpoint"
        )
    if (
        int(metrics.get("sequence_schema_version", 0)) < 2
        or metrics.get("event_protocol") != "source_intervals_v2"
    ):
        raise RuntimeError(
            "Promotion requires sequence schema v2 interval evaluation"
        )
    checkpoint = torch.load(
        candidate,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("checkpoint_schema") != "multitask_tcn_v3":
        raise RuntimeError("Only multitask_tcn_v3 candidates can be promoted")

    formal.parent.mkdir(parents=True, exist_ok=True)
    backup = formal.with_suffix(formal.suffix + ".previous")
    temporary = formal.with_suffix(formal.suffix + ".promotion.tmp")
    candidate_hash = _sha256(candidate)
    if formal.exists():
        shutil.copy2(formal, backup)
    shutil.copy2(candidate, temporary)
    if _sha256(temporary) != candidate_hash:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Temporary checkpoint hash mismatch")
    os.replace(temporary, formal)
    report = {
        "schema_version": 1,
        "promoted": True,
        "checkpoint_schema": "multitask_tcn_v3",
        "candidate": str(candidate),
        "candidate_sha256": candidate_hash,
        "formal_checkpoint": str(formal),
        "formal_sha256": _sha256(formal),
        "previous_checkpoint_backup": (
            str(backup) if backup.exists() else None
        ),
        "final_gate": str(final_gate_path),
        "final_gate_sha256": _sha256(final_gate_path),
        "candidate_metrics": str(metrics_path),
        "candidate_metrics_sha256": _sha256(metrics_path),
    }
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
