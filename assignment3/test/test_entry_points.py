"""Check the relocated commands without downloads or changes to real artifacts."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assignment3.scripts import audit_metadata, download_images, prepare_data
from assignment3.src.utils.paths import ROOT


class EntryPointTests(unittest.TestCase):
    def test_help_from_module_and_script_needs_no_local_dataset(self):
        # Run away from the data directory, including the documented module form.
        with tempfile.TemporaryDirectory() as directory:
            for name in ("audit_metadata", "download_images", "prepare_data"):
                commands = [
                    (ROOT, ["-m", f"assignment3.scripts.{name}"]),
                    (Path(directory), [*(["-S"] if name == "audit_metadata" else []),
                                       str(ROOT / f"assignment3/scripts/{name}.py")]),
                ]
                for cwd, command in commands:
                    with self.subTest(name=name, cwd=cwd):
                        result = subprocess.run(
                            [sys.executable, *command, "--help"], cwd=cwd,
                            capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("usage:", result.stdout)

    def test_download_command_passes_scope_and_source_to_runner(self):
        with patch.object(download_images, "run_downloads") as run:
            download_images.main(["--run-name", "example", "--per-class", "0",
                                  "--seed", "44", "--image-source", "original"])
        args = run.call_args.args[0]
        self.assertEqual((args.run_name, args.per_class, args.seed, args.image_source),
                         ("example", 0, 44, "original"))

    def test_invalid_download_settings_never_start_runner(self):
        with patch.object(download_images, "run_downloads") as run, patch("sys.stderr"):
            with self.assertRaises(SystemExit) as error:
                download_images.main(["--workers", "33"])
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_prepare_command_passes_fixed_run_to_runner(self):
        with patch.object(prepare_data, "prepare_run") as run:
            prepare_data.main([])
        args = run.call_args.args[0]
        self.assertEqual((args.run_name, args.seed, args.review_per_class),
                         ("full_seed44_original", 44, 5))

    def test_audit_writes_only_explicit_temporary_output(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            metadata = folder / "metadata.json"
            metadata.write_text('[{"image_id":"a","section":"Health","headline":"A headline"}]',
                                encoding="utf-8")
            output = folder / "audit.json"
            audit_metadata.main(["--metadata", str(metadata), "--output", str(output),
                                 "--source-revision", "fixture", "--retrieved-date", "2026-11-05"])
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["records"], 1)
            self.assertEqual(report["class_counts"], {"Health": 1})
            self.assertEqual(report["source_revision"], "fixture")


if __name__ == "__main__":
    unittest.main()
