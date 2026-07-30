from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a transparent true-NIR/thermal report from the formal "
            "stratified evaluation output."
        )
    )
    parser.add_argument("--metrics", default="outputs/formal/metrics.json")
    parser.add_argument(
        "--output", default="outputs/formal/infrared_metrics.json"
    )
    parser.add_argument(
        "--modality",
        choices=("nir", "thermal"),
        default="thermal",
    )
    parser.add_argument(
        "--dataset",
        default="tsf",
        help="Expected external dataset name for the evidence declaration",
    )
    parser.add_argument(
        "--pose-cache-summary",
        help="Optional pose-cache summary containing coverage_by_modality.",
    )
    parser.add_argument(
        "--evaluation-role",
        choices=("independent_holdout", "consumed_diagnostic"),
        default="independent_holdout",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = Path(args.metrics)
    payload = json.loads(source.read_text(encoding="utf-8"))
    classification = (
        payload.get("stratified", {})
        .get("modality", {})
        .get(args.modality)
    )
    events = (
        payload.get("event_stratified", {})
        .get("modality", {})
        .get(args.modality)
    )
    if not classification or not events:
        raise RuntimeError(
            f"No {args.modality!r} subset exists in {source}; simulated "
            "grayscale variants are intentionally not accepted"
        )
    state_events = events.get("tcn_state_machine", {})
    sources = state_events.get("sources", {})
    expected_prefix = args.dataset.strip().lower()
    independent = (
        args.evaluation_role == "independent_holdout"
        and bool(sources)
        and all(
        str(key).lower().startswith(expected_prefix + ":")
        for key in sources
        )
    )
    pose_coverage = None
    if args.pose_cache_summary:
        pose_summary_path = Path(args.pose_cache_summary)
        pose_summary = json.loads(
            pose_summary_path.read_text(encoding="utf-8")
        )
        pose_coverage = (
            pose_summary.get("coverage_by_modality", {})
            .get(args.modality)
        )
    report = {
        "schema_version": 2,
        "modality": args.modality,
        "dataset": args.dataset,
        "evaluation_role": args.evaluation_role,
        "independent_test": independent,
        "sample_count": int(classification.get("samples", 0)),
        "videos": len(sources),
        "pose_coverage": pose_coverage,
        "classification": classification,
        "events": state_events,
        "source_metrics": str(source.resolve()),
        "warning": (
            None
            if independent
            else "Sources are missing or are not exclusively from the declared dataset."
        ),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "modality": args.modality,
                "samples": report["sample_count"],
                "videos": report["videos"],
                "independent_test": independent,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
