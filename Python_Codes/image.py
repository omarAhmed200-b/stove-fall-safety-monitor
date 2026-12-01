"""Run the integrated monitor on one image or all images in a folder."""

import argparse
import sys
from pathlib import Path

from integrated_monitor import main as run_monitor


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    raise FileNotFoundError(f"Image file or folder not found: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run integrated stove and fall detection on one image or a folder of images."
    )
    parser.add_argument(
        "--source",
        default=str(ROOT / "Test_Images"),
        help="Image file or folder. Default: Test_Images",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open an image window.")
    args, monitor_args = parser.parse_known_args()

    sources = image_files(Path(args.source))
    if not sources:
        raise FileNotFoundError(f"No supported images found in: {args.source}")

    for source in sources:
        print(f"[INFO] Processing image: {source}")
        command = [sys.argv[0], "--source", str(source), *monitor_args]
        if args.no_show:
            command.append("--no-show")
        sys.argv = command
        run_monitor()


if __name__ == "__main__":
    main()
