from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reliably resume one byte range into a local part file."
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=40)
    parser.add_argument("--chunk-mib", type=int, default=2)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.start < 0 or args.end < args.start:
        raise ValueError("Invalid byte range")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = args.end - args.start + 1
    current = destination.stat().st_size if destination.is_file() else 0
    if current > expected:
        raise RuntimeError(
            f"Existing part is too large: {current} > expected {expected}"
        )
    if current == expected:
        print(f"Already complete: {destination}", flush=True)
        return 0

    for attempt in range(1, args.attempts + 1):
        current = destination.stat().st_size if destination.is_file() else 0
        if current == expected:
            print(f"Complete: {destination} ({expected} bytes)", flush=True)
            return 0
        absolute_start = args.start + current
        headers = {
            "Range": f"bytes={absolute_start}-{args.end}",
            "Accept-Encoding": "identity",
        }
        try:
            with requests.get(
                args.url,
                headers=headers,
                stream=True,
                timeout=(30, 120),
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206, got {response.status_code}"
                    )
                content_range = response.headers.get("Content-Range", "")
                expected_prefix = f"bytes {absolute_start}-{args.end}/"
                if not content_range.startswith(expected_prefix):
                    raise RuntimeError(
                        f"Unexpected Content-Range: {content_range!r}"
                    )
                with destination.open("ab") as handle:
                    for chunk in response.iter_content(
                        chunk_size=args.chunk_mib * 1024 * 1024
                    ):
                        if chunk:
                            handle.write(chunk)
                print(
                    f"attempt={attempt} received range "
                    f"{absolute_start}-{args.end}",
                    flush=True,
                )
        except (requests.RequestException, OSError, RuntimeError) as exc:
            current = destination.stat().st_size if destination.is_file() else 0
            print(
                f"attempt={attempt} retry size={current}/{expected}: {exc}",
                flush=True,
            )
            time.sleep(min(30, attempt * 2))

    current = destination.stat().st_size if destination.is_file() else 0
    raise RuntimeError(
        f"Download incomplete after {args.attempts} attempts: "
        f"{current}/{expected} bytes"
    )


if __name__ == "__main__":
    raise SystemExit(main())
