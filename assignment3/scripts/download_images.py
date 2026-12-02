"""Download N24News images with bounded retries, image validation and resume."""

import argparse
from pathlib import Path
import sys

# Support both direct script execution and `python -m` from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import re
from assignment3.src.data.download import run_downloads
from assignment3.src.utils.paths import ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/assignment3/raw/nytimes_dataset.json")
    parser.add_argument("--per-class", type=int, default=0, help="0 selects all metadata groups (default); positive values cap each class")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--run-name", default="full_seed44_original")
    parser.add_argument("--image-source", choices=("metadata", "original"), default="original",
                        help="original removes query-only rendering parameters from the same public image asset URL")
    parser.add_argument("--diagnostic-timeout", type=int, default=0)
    args = parser.parse_args(argv)
    if args.per_class < 0 or args.workers not in range(1, 33) or args.retries < 0 or args.timeout <= 0:
        parser.error("Invalid per-class/workers/retries/timeout setting")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        parser.error("run-name must contain only letters, numbers, underscores or hyphens")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_downloads(args)


if __name__ == "__main__":
    main()
