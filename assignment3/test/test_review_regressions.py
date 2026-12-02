"""Regression coverage for the full-project reliability review."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from assignment3.src.engine.checkpoint import save_checkpoint
from assignment3.src.utils.config import load_config, validate_config
from assignment3.src.utils.processes import run_logged_process
from assignment3.src.utils.train_cli import parse_args
from assignment3.scripts import run_training


class ReviewRegressionTests(unittest.TestCase):
    def test_supervisor_launches_exactly_one_named_run_without_loading_model(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            with patch.object(run_training, "resolve_path", side_effect=lambda p: root / p), \
                 patch.object(run_training, "load_config", return_value={"experiment": {"seed": 44}}), \
                 patch.object(run_training, "run_logged_process", return_value=0) as launch:
                run_training.main(["--model", "concat", "--run-name", "example"])
            launch.assert_called_once()
            command = launch.call_args.args[0]
            self.assertIn("assignment3.scripts.train", command)
            self.assertEqual(command[command.index("--run-name") + 1], "example")

    def test_invalid_numeric_config_rejected_before_model_loading(self):
        for section, key, value in (("model", "fusion_dim", "wrong"), ("model", "dropout", True),
                                    ("training", "lr", float("nan")),
                                    ("training", "weight_decay", float("inf"))):
            config = load_config("configs/assignment3-cross-attention.yaml")
            config[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(config)

    def test_failed_checkpoint_write_preserves_previous_file(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            path.write_bytes(b"previous valid checkpoint")
            def partial_write(data, target):
                Path(target).write_bytes(b"partial data")
                raise OSError("simulated storage failure")
            with patch("assignment3.src.engine.checkpoint.torch.save", side_effect=partial_write):
                with self.assertRaises(OSError):
                    save_checkpoint(path, model, optimizer, 2, {}, {})
            self.assertEqual(path.read_bytes(), b"previous valid checkpoint")
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_child_crash_marks_run_failed_and_preserves_error_context(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(folder)
            run = root / "run"
            run.mkdir()
            (run / "status.json").write_text(json.dumps({"state": "running", "model": "concat"}))
            command = [sys.executable, "-u", "-c", "print('last batch',flush=True); import os; os._exit(7)"]
            code = run_logged_process(command, root, root / "run.log", run)
            self.assertEqual(code, 7)
            status = json.loads((run / "status.json").read_text())
            self.assertEqual((status["state"], status["exit_code"], status["model"]), ("failed", 7, "concat"))
            self.assertIn("last batch", output.getvalue())
            self.assertIn("last batch", (root / "run.log").read_text())

    def test_successful_child_does_not_change_completed_run(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            run = root / "run"
            run.mkdir()
            status = run / "status.json"
            status.write_text(json.dumps({"state": "complete"}))
            original = status.read_bytes()
            self.assertEqual(run_logged_process([sys.executable, "-c", "print('done')"], root, root / "run.log", run), 0)
            self.assertEqual(status.read_bytes(), original)

    def test_worker_and_supervisor_share_argument_validation(self):
        args = parse_args(["--model", "concat", "--resume-run", "example"])
        self.assertEqual((args.model, args.resume_run, args.device), ("concat", "example", "cuda"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--model", "concat", "--resume-run", "example", "--smoke"])


if __name__ == "__main__":
    unittest.main()
