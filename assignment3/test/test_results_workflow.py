"""Result integrity and explicit stage boundaries. Authored separately from execution."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from assignment3.src.metrics.results import classification_report, load_run_results, prediction_cases
from assignment3.scripts.after_concat import build_stage_command, validate_ablation_recipe, require_stage


class ResultWorkflowTests(unittest.TestCase):
    def fixture(self, root):
        root = Path(root)
        rows = [{"sample_id": str(i), "label_id": label, "label": "ABC"[label],
                 "split": "validation", "headline": f"Headline {i}", "image_path": f"{i}.jpg"}
                for i, label in enumerate([0, 0, 1, 1])]
        manifest, mapping = root / "validation.jsonl", root / "labels.json"
        manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        mapping.write_text(json.dumps({"A": 0, "B": 1, "C": 2}), encoding="utf-8")
        checkpoint = root / "best.pt"
        checkpoint.write_bytes(b"fixture: no model is loaded")
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        config = {"model": {"name": "concat", "image_encoder": "resnet18", "image_weights": "V1",
                            "text_encoder": "distilbert", "text_revision": "fixed"},
                  "data": {"max_length": 64},
                  "prepared_data": {"validation_manifest": str(manifest), "label_mapping": str(mapping)},
                  "provenance": {"manifest_sha256": {"train": "fixed", "validation": digest(manifest), "test": "fixed"},
                                 "label_mapping_sha256": digest(mapping)},
                  "continuation": {"from_epoch": 1, "parent_recorded_seconds": 100}}
        score = classification_report([0, 0, 1, 1], [0, 1, 1, 2], list("ABC"))
        summary = {"model": "concat", "validation": {"accuracy": score["accuracy"], "macro_f1": score["macro_f1"], "loss": 1.0},
                   "best_epoch": 1, "epochs_completed": 2, "parameter_counts": {"trainable_params": 5},
                   "training_and_validation_seconds": 10, "checkpoint": str(checkpoint)}
        artifacts = {"status": {"state": "complete"}, "config": config, "summary": summary,
                     "history": {"best_epoch": 1, "history": [
                         {"epoch": i, "train_metrics": summary["validation"], "val_metrics": summary["validation"]}
                         for i in (1, 2)]},
                     "best_validation_predictions": {"epoch": 1, "sample_ids": [str(i) for i in range(4)],
                                                     "y_true": [0, 0, 1, 1], "y_pred": [0, 1, 1, 2]}}
        for name, content in artifacts.items():
            (root / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
        return artifacts

    def test_metrics_known_answer_include_absent_class(self):
        report = classification_report([0, 0, 1, 1], [0, 1, 1, 2], list("ABC"))
        self.assertEqual(report["accuracy"], 0.5)
        self.assertAlmostEqual(report["macro_f1"], 7 / 18)
        self.assertEqual(report["confusion_matrix"], [[1, 1, 0], [0, 1, 1], [0, 0, 0]])
        self.assertEqual(report["per_class"][2]["support"], 0)
        with self.assertRaises(ValueError):
            classification_report([0], [-1], list("ABC"))

    def test_reordered_predictions_are_rejected_and_time_is_segment_only(self):
        with tempfile.TemporaryDirectory() as root:
            artifacts = self.fixture(root)
            result = load_run_results(root)
            self.assertEqual(result["table_row"]["time_scope"], "continuation segment only")
            self.assertEqual(result["table_row"]["training_and_validation_seconds"], 10)
            predictions = artifacts["best_validation_predictions"]
            predictions["sample_ids"].reverse()
            (Path(root) / "best_validation_predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_run_results(root)

    def test_summary_metric_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            artifacts = self.fixture(root)
            artifacts["summary"]["validation"]["macro_f1"] = 1.0
            (Path(root) / "summary.json").write_text(json.dumps(artifacts["summary"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_run_results(root)

    def test_cases_are_aligned_observed_correctness_groups(self):
        with tempfile.TemporaryDirectory() as root:
            self.fixture(root)
            fusion = load_run_results(root)
            image, text = copy.deepcopy(fusion), copy.deepcopy(fusion)
            image["summary"]["model"] = "image_only"
            text["summary"]["model"] = "text_only"
            image["predictions"]["y_pred"] = [1, 0, 2, 0]
            text["predictions"]["y_pred"] = [1, 1, 1, 0]
            cases = prediction_cases(image, text, fusion, limit=1)
            self.assertEqual(cases["groups"]["text_wrong_fusion_right"]["count"], 1)
            self.assertEqual(cases["groups"]["all_wrong"]["count"], 1)
            self.assertEqual(cases["groups"]["any_unimodal_right_fusion_wrong"]["count"], 1)

    def test_stage_commands_never_chain_smoke_and_training(self):
        name, command = build_stage_command("smoke", "example", "f2.yaml", "ablation.yaml")
        self.assertEqual(name, "example_smoke")
        self.assertIn("--smoke", command)
        name, command = build_stage_command("train-ablation", "example", "f2.yaml", "ablation.yaml")
        self.assertNotIn("--smoke", command)
        self.assertNotIn("--resume-run", command)
        self.assertEqual(command[command.index("--config") + 1], "ablation.yaml")

    def test_ablation_rejects_changed_seed_or_training_recipe(self):
        f2 = {"model": {"name": "cross_attention", "fusion_dim": 16, "attention_heads": 4}, "experiment": {"seed": 44}}
        control = {"model": {"name": "concat", "fusion_dim": 16}, "experiment": {"seed": 44}}
        validate_ablation_recipe(f2, control)
        control["experiment"]["seed"] = 45
        with self.assertRaises(ValueError):
            validate_ablation_recipe(f2, control)

    def test_stale_smoke_stage_cannot_authorize_training(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "stages" / "smoke"
            folder.mkdir(parents=True)
            (folder / "status.json").write_text(json.dumps({"state": "complete", "fingerprint": "old"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                require_stage(Path(root), "smoke", "new")


if __name__ == "__main__":
    unittest.main()
