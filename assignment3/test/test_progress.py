"""Progress output, ETA and inference equivalence using tiny CPU batches."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from assignment3.src.engine.evaluator import evaluate
from assignment3.src.utils.progress import BatchProgress, format_duration


class ProgressTests(unittest.TestCase):
    def test_batch_eta_and_complete_json(self):
        stream = io.StringIO()
        clock = iter([0, 0, 5, 20])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "progress.json"
            progress = BatchProgress("train", 4, epoch=2, epochs=20, path=path,
                                     stream=stream, clock=lambda: next(clock))
            progress.update(1, 32, 1.5)
            self.assertIn("Epoch 2/20 | Train", stream.getvalue())
            self.assertIn("1/4 (25.0%)", stream.getvalue())
            self.assertIn("ETA=00:15", stream.getvalue())
            progress.update(4, 128, 1.0)
            state = json.loads(path.read_text())
            self.assertEqual(state["percent"], 100)
            self.assertEqual(state["eta_seconds"], 0)
            self.assertEqual(state["samples"], 128)

    def test_duration_formats_unknown_and_hours(self):
        self.assertEqual(format_duration(None), "--:--")
        self.assertEqual(format_duration(65), "01:05")
        self.assertEqual(format_duration(3661), "1:01:01")

    def test_validation_progress_preserves_metrics_and_predictions(self):
        class ToyModel(torch.nn.Module):
            def forward(self, batch):
                return batch["features"]
        rows = [{"features": torch.tensor([3., 0.]), "labels": 0, "sample_ids": str(i)}
                for i in range(4)]
        loader = torch.utils.data.DataLoader(rows, batch_size=2)
        model = ToyModel()
        loss = torch.nn.CrossEntropyLoss()
        expected = evaluate(model, loader, loss, "cpu", 2)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as stream:
            path = Path(folder) / "progress.json"
            actual = evaluate(model, loader, loss, "cpu", 2, progress_path=path,
                              epoch=1, epochs=20, show_progress=True)
            self.assertEqual(actual, expected)
            state = json.loads(path.read_text())
            self.assertEqual((state["stage"], state["batches"], state["samples"]), ("validation", 2, 4))
            self.assertIn("Epoch 1/20 | Validation", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
