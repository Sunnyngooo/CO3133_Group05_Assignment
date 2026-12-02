"""Exercise the moved preparation workflow using isolated synthetic metadata."""

from collections import Counter
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.src.data import preparation
from assignment3.src.data.metadata import selection_digest


class PreparationWorkflowTests(unittest.TestCase):
    def test_preparation_connects_split_statistics_and_report_modules(self):
        # Satisfy the real minimum scope without reading real corpus images.
        # Grouping/image decoding have separate tests; replace only these costly
        # steps here so the moved orchestration can be checked in a small fixture.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = "fixture"
            source = root / "data/assignment3/processed" / run
            source.mkdir(parents=True)
            raw = root / "data/assignment3/raw"
            raw.mkdir(parents=True)
            (root / "sample.jpg").write_bytes(b"existence-only fixture")
            selected = [{
                "image_id": str(i), "section": f"Class{i % 5}",
                "headline": f"Headline {i}", "metadata_group": f"meta_{i}",
                "image_url": f"https://img/{i}", "article_url": f"https://news/{i}",
            } for i in range(5000)]
            (source / "selection.json").write_text(json.dumps(selected), encoding="utf-8")
            (raw / "nytimes_dataset.json").write_text(json.dumps(selected), encoding="utf-8")
            download_summary = {
                "selection_sha256": selection_digest(selected), "per_class_cap": 0,
                "image_source": "original", "status_counts": {"cached": 5000},
                "total_valid_file_bytes": 5000, "elapsed_seconds": 1,
            }
            (source / "download_summary.json").write_text(json.dumps(download_summary), encoding="utf-8")
            with (source / "image_audit.csv").open("w", encoding="utf-8", newline="") as stream:
                fields = ["image_id", "status", "path", "pixel_sha256", "file_sha256",
                          "width", "height", "bytes", "image_source"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows({
                    "image_id": str(i), "status": "cached", "path": "sample.jpg",
                    "pixel_sha256": str(i), "file_sha256": str(i),
                    "width": 80, "height": 60, "bytes": 1, "image_source": "original",
                } for i in range(5000))

            def singleton_groups(rows):
                for row in rows:
                    row["group_id"] = f"group_{row['image_id']}"
                return [[row] for row in rows], []

            args = SimpleNamespace(run_name=run, seed=44, review_per_class=5)
            with patch.object(preparation, "ROOT", root), \
                    patch.object(preparation, "build_groups", side_effect=singleton_groups), \
                    patch.object(preparation, "plot_eda"), \
                    patch.object(preparation, "make_review_gallery", return_value=[]), \
                    patch("builtins.print"):
                preparation.prepare_run(args)
            output = root / "outputs/assignment3" / run
            summary = json.loads((output / "eda_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["run_name"], run)
            self.assertEqual(summary["prepared_pairs"], 5000)
            self.assertEqual(summary["classes"], 5)
            self.assertEqual(summary["selection_scope"], "full_metadata")
            self.assertEqual(summary["split_counts"], {"train": 4000, "validation": 500, "test": 500})
            self.assertEqual(summary["excluded"], {})
            self.assertIn("5,000", (output / "EDA.md").read_text(encoding="utf-8"))
            mapping = json.loads((source / "label_mapping.json").read_text(encoding="utf-8"))
            self.assertEqual(mapping, {f"Class{i}": i for i in range(5)})
            counts = Counter()
            for name in ("train", "validation", "test"):
                rows = [json.loads(line) for line in (source / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
                counts.update(row["label"] for row in rows)
            self.assertEqual(counts, {f"Class{i}": 1000 for i in range(5)})


if __name__ == "__main__":
    unittest.main()
