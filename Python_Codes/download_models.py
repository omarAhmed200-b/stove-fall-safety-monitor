#!/usr/bin/env python3
"""Download the model files required by the integrated safety monitor.

Files are downloaded only when the local copy is missing or clearly incomplete.
The URLs are maintained by Ultralytics and OpenAI respectively.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "Models"

MODELS = {
    "yolov8s-worldv2.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt",
        "minimum_bytes": 20 * 1024 * 1024,
    },
    "yolov8n-pose.pt": {
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt",
        "minimum_bytes": 5 * 1024 * 1024,
    },
    "clip/ViT-B-32.pt": {
        "url": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18bbf6e0f0c0d3e2b271c4d9a0f1b5b6/ViT-B-32.pt",
        "minimum_bytes": 300 * 1024 * 1024,
    },
}


def valid(path: Path, minimum_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= minimum_bytes


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "stove-fall-safety-monitor"})
    print(f"Downloading {destination.name} ...")
    try:
        with urllib.request.urlopen(request) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Download all files again.")
    parser.add_argument("--check", action="store_true", help="Only report whether valid files are present.")
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    missing = []
    for relative_name, metadata in MODELS.items():
        destination = MODELS_DIR / relative_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not args.force and valid(destination, metadata["minimum_bytes"]):
            print(f"OK: {destination.relative_to(ROOT)}")
            continue
        if args.check:
            missing.append(destination.relative_to(ROOT))
            continue
        download(metadata["url"], destination)
        if not valid(destination, metadata["minimum_bytes"]):
            print(f"ERROR: Downloaded file is incomplete: {destination}", file=sys.stderr)
            return 1
        print(f"Saved: {destination.relative_to(ROOT)}")

    if missing:
        print("Missing or incomplete model files:", ", ".join(map(str, missing)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
