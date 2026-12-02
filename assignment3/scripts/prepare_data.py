"""Build audited, conservatively grouped N24News manifests and EDA artifacts."""

import argparse
from pathlib import Path
import sys

# Support both direct script execution and `python -m` from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import re
from assignment3.src.data.preparation import prepare_run


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="full_seed44_original")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--review-per-class", type=int, default=5)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name) or args.review_per_class < 1:
        parser.error("Invalid run-name or review-per-class")
    return args


def main(argv=None):
    args = parse_args(argv)
    prepare_run(args)


if __name__ == "__main__":
    main()
