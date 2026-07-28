from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Atomically assemble ordered byte-range download parts."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--parts", type=int, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument(
        "--verify-tar",
        action="store_true",
        help="Open the completed archive and count regular files",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_dir = Path(args.input_dir)
    paths = [
        input_dir / f"{args.prefix}.part{index:02d}"
        for index in range(args.parts)
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing download parts: {missing}")
    sizes = [path.stat().st_size for path in paths]
    if sum(sizes) != args.expected_bytes:
        raise RuntimeError(
            f"Part bytes total {sum(sizes)} != expected {args.expected_bytes}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".assembling")
    digest = hashlib.sha256()
    with temporary.open("wb") as destination:
        for path in paths:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(16 * 1024 * 1024), b""):
                    destination.write(block)
                    digest.update(block)
        destination.flush()
        os.fsync(destination.fileno())
    if temporary.stat().st_size != args.expected_bytes:
        raise RuntimeError("Assembled file size changed before commit")
    os.replace(temporary, output)

    regular_files = None
    if args.verify_tar:
        with tarfile.open(output, "r") as archive:
            regular_files = sum(member.isfile() for member in archive)
    report = {
        "output": str(output.resolve()),
        "bytes": output.stat().st_size,
        "sha256": digest.hexdigest(),
        "parts": [
            {"path": str(path.resolve()), "bytes": size}
            for path, size in zip(paths, sizes, strict=True)
        ],
        "tar_regular_files": regular_files,
    }
    if args.report:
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
