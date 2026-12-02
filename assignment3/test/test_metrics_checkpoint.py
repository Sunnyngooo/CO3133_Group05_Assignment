"""Known-answer metrics and round-trip checks for reused Assignment 1 helpers."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("torch", "sklearn"))
if AVAILABLE:
    import torch
    from assignment3.src.engine.checkpoint import load_checkpoint, save_checkpoint
    from assignment3.src.metrics.cls_metrics import compute_classification_metrics, compute_confusion_matrix


@unittest.skipUnless(AVAILABLE, "Install training dependencies")
class MetricsCheckpointTests(unittest.TestCase):
    def test_known_accuracy_and_macro_f1_include_all_requested_classes(self):
        truth, prediction = [0,1,1,2], [0,1,0,2]
        metrics = compute_classification_metrics(truth, prediction, 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 7/9)
        self.assertAlmostEqual(compute_classification_metrics(truth, prediction, 24)["macro_f1"], 7/72)
        self.assertEqual(compute_confusion_matrix(truth, prediction, 3).tolist(),
                         [[1,0,0],[1,1,0],[0,0,1]])

    def test_checkpoint_restores_weights_optimizer_epoch_and_traceability(self):
        model = torch.nn.Linear(4, 3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        torch.nn.functional.cross_entropy(model(torch.ones(2,4)), torch.tensor([0,1])).backward()
        optimizer.step()
        expected = {name: value.clone() for name,value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"best.pt"
            config = {"seed":44,"data_hash":"example_hash","text_revision":"pinned_revision"}
            save_checkpoint(path, model, optimizer, 3, {"macro_f1":0.5}, config)
            restored = torch.nn.Linear(4,3)
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            checkpoint = load_checkpoint(path, restored, "cpu", restored_optimizer)
            self.assertEqual(checkpoint["epoch"], 3)
            self.assertEqual(checkpoint["config"], config)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.001)
            for name,value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, expected[name]))


if __name__ == "__main__":
    unittest.main()
