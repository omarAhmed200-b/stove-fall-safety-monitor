"""Run the integrated stove and fall monitor on a recorded video."""

import argparse
import sys

from integrated_monitor import main as run_monitor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run integrated stove and fall detection on a video file."
    )
    parser.add_argument("--source", required=True, help="Path to a video file.")
    args, monitor_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], "--source", args.source, *monitor_args]
    run_monitor()


if __name__ == "__main__":
    main()
