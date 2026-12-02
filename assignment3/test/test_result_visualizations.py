"""Render synthetic artifacts and verify sample identity in qualitative galleries."""

import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from assignment3.scripts.summarize_results import export_results
from assignment3.src.metrics.results import classification_report
from assignment3.src.visualization.results import plot_prediction_gallery


class VisualizationTests(unittest.TestCase):
    def make_run(self, root, model, manifest, mapping, predicted):
        root.mkdir()
        checkpoint = root / "best.pt"
        checkpoint.write_bytes(b"fixture only: no model loaded")
        report = classification_report([0, 0, 1, 1], predicted, ["A", "B", "C"])
        metrics = {"accuracy": report["accuracy"], "macro_f1": report["macro_f1"], "loss": 1.0}
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        config = {"model": {"name": model, "image_encoder": "resnet18", "image_weights": "V1",
                            "text_encoder": "distilbert", "text_revision": "fixed"},
                  "data": {"max_length": 64},
                  "prepared_data": {"validation_manifest": str(manifest), "label_mapping": str(mapping)},
                  "provenance": {"manifest_sha256": {"train": "fixed", "validation": digest(manifest), "test": "fixed"},
                                 "label_mapping_sha256": digest(mapping)}}
        artifacts = {"config": config, "status": {"state": "complete"},
            "summary": {"model": model, "best_epoch": 1, "epochs_completed": 1, "validation": metrics,
                        "training_and_validation_seconds": 1, "checkpoint": str(checkpoint),
                        "parameter_counts": {"total_params": 10, "trainable_params": 4, "non_trainable_params": 6}},
            "history": {"best_epoch": 1, "history": [{"epoch": 1, "train_metrics": metrics, "val_metrics": metrics}]},
            "best_validation_predictions": {"epoch": 1, "sample_ids": [str(i) for i in range(4)],
                                            "y_true": [0, 0, 1, 1], "y_pred": predicted}}
        for name, data in artifacts.items():
            (root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        return root

    def test_full_export_contains_four_models_and_traceable_gallery_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for i, label in enumerate([0, 0, 1, 1]):
                image = root / f"image_{i}.png"
                Image.new("RGB", (60, 40), (i * 50, 40, 80)).save(image)
                rows.append({"sample_id": str(i), "split": "validation", "label_id": label,
                             "label": "ABC"[label], "headline": f"Synthetic headline {i}", "image_path": str(image)})
            manifest, mapping = root / "manifest.jsonl", root / "labels.json"
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            mapping.write_text(json.dumps({"A": 0, "B": 1, "C": 2}), encoding="utf-8")
            settings = [("image_only", [1, 0, 0, 0]), ("text_only", [0, 1, 1, 0]),
                        ("concat", [0, 0, 1, 2]), ("cross_attention", [0, 1, 1, 2])]
            runs = [self.make_run(root / name, name, manifest, mapping, predicted) for name, predicted in settings]
            output = export_results(runs, root / "report", ("image_only", "text_only", "cross_attention"), gallery_limit=2)
            self.assertEqual(json.loads((output / "status.json").read_text())["state"], "complete")
            comparison = json.loads((output / "comparison.json").read_text())
            self.assertEqual([row["model"] for row in comparison], [name for name, _ in settings])
            html = (output / "index.html").read_text(encoding="utf-8")
            self.assertIn("F2 Cross-attention", html)
            gallery = json.loads((output / "gallery_manifest.json").read_text())
            self.assertEqual(gallery["selected_sample_ids"]["all_wrong"], ["3"])
            self.assertEqual(gallery["selected_sample_ids"]["image_wrong_fusion_right"], ["0", "2"])
            self.assertEqual(gallery["selected_sample_ids"]["all_right"], [])
            figures = list(output.rglob("*.png"))
            self.assertEqual(len(figures), 28)
            for path in figures:
                with Image.open(path) as image:
                    image.verify()

    def test_empty_group_renders_without_inventing_examples(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "empty.png"
            ids = plot_prediction_gallery("all_right", {"examples": [], "count": 0, "fraction": 0},
                                          ["A", "B"], target)
            self.assertEqual(ids, [])
            self.assertTrue(target.is_file())

    def test_gallery_reports_missing_source_image(self):
        with tempfile.TemporaryDirectory() as folder:
            group = {"count": 1, "fraction": 1, "examples": [{"sample_id": "missing",
                "headline": "Synthetic headline", "image_path": "missing.png", "truth": 0,
                "image_prediction": 0, "text_prediction": 0, "fusion_prediction": 0}]}
            with self.assertRaises(FileNotFoundError):
                plot_prediction_gallery("all_right", group, ["A"], Path(folder) / "gallery.png", root=folder)


if __name__ == "__main__":
    unittest.main()
