from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare seeded TCN checkpoints from two deterministic runs."
    )
    parser.add_argument("--left-template", required=True)
    parser.add_argument("--right-template", required=True)
    parser.add_argument("--seeds", default="42,52,62")
    parser.add_argument(
        "--output",
        default="outputs/formal/reproducibility_report.json",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    comparisons: list[dict[str, object]] = []
    all_exact = True
    for seed in seeds:
        left_path = Path(args.left_template.format(seed=seed))
        right_path = Path(args.right_template.format(seed=seed))
        left = torch.load(left_path, map_location="cpu", weights_only=True)
        right = torch.load(right_path, map_location="cpu", weights_only=True)
        left_state = left["state_dict"]
        right_state = right["state_dict"]
        if set(left_state) != set(right_state):
            raise RuntimeError(f"State-dict keys differ for seed {seed}")
        exact = True
        maximum = 0.0
        for name in left_state:
            first = left_state[name]
            second = right_state[name]
            if first.shape != second.shape:
                raise RuntimeError(f"Tensor shape differs for {seed}:{name}")
            exact &= bool(torch.equal(first, second))
            maximum = max(
                maximum,
                float(torch.max(torch.abs(first - second)).item()),
            )
        metadata_equal = (
            left["selection_score"] == right["selection_score"]
            and left["training_config"] == right["training_config"]
            and left["validation_report"] == right["validation_report"]
        )
        all_exact &= exact and metadata_equal
        comparisons.append(
            {
                "seed": seed,
                "left": str(left_path.resolve()),
                "right": str(right_path.resolve()),
                "state_dict_exact": exact,
                "maximum_absolute_difference": maximum,
                "selection_metadata_equal": metadata_equal,
            }
        )
    report = {
        "seeds": seeds,
        "all_exact": all_exact,
        "comparisons": comparisons,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all_exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
