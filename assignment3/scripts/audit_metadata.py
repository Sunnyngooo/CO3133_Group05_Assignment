"""Audit local N24News metadata without downloading images or training models."""

import argparse
from pathlib import Path
import sys

# Support both direct script execution and `python -m` from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from assignment3.src.data.statistics import audit


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/assignment3/raw/nytimes_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/assignment3/metadata_audit.json"))
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--retrieved-date", required=True)
    args = parser.parse_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    result = audit(args.metadata)
    result.update({
        "source_revision": args.source_revision,
        "source_url": f"https://raw.githubusercontent.com/billywzh717/N24News/{args.source_revision}/nytimes_dataset.json",
        "retrieved_date": args.retrieved_date,
        "license_status": "not_explicitly_stated_in_author_repository",
        "instructor_approval": "not_recorded",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {result['records']} records across {len(result['class_counts'])} classes")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
