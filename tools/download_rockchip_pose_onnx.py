from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


OFFICIAL_URL = (
    "https://ftrg.zbox.filez.com/v2/delivery/data/"
    "95f00b0fc900458ba134f8b180b3f7a1/"
    "examples/yolov8_pose/yolov8n-pose.onnx"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Rockchip's official optimized YOLOv8n-pose ONNX."
    )
    parser.add_argument(
        "--output",
        default="models/pose/yolov8n-pose-rockchip.onnx",
    )
    parser.add_argument("--url", default=OFFICIAL_URL)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    try:
        urllib.request.urlretrieve(args.url, temporary)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    import onnx

    model = onnx.load(str(output), load_external_data=False)
    outputs = [item.name for item in model.graph.output]
    if len(outputs) != 4:
        output.unlink()
        raise RuntimeError(
            f"Official download did not expose the expected four outputs: {outputs}"
        )
    metadata = {
        "source": args.url,
        "path": str(output.resolve()),
        "bytes": output.stat().st_size,
        "sha256": _sha256(output),
        "outputs": outputs,
    }
    output.with_suffix(output.suffix + ".source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
