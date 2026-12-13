"""Default runs reuse stable paths while explicit paths stay protected."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from mds.cli import main
from mds.io.output import create_run_directory


class OutputTests(unittest.TestCase):
    def test_repeated_runs_reuse_directory_and_preserve_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "analysis_results"
            root.mkdir()
            marker = root / "existing.txt"
            marker.write_text("keep", encoding="utf-8")
            first = create_run_directory(root / "pca", reuse=True)
            second = create_run_directory(root / "pca", reuse=True)
            self.assertEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_explicit_path_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results"
            self.assertEqual(create_run_directory(path), path.resolve())
            with self.assertRaisesRegex(FileExistsError, "Choose a new --output"):
                create_run_directory(path)

    def test_cli_defaults_and_explicit_override(self):
        with patch("mds.cli.run_analysis_batch", return_value=0) as run:
            main([], base=Path("project"), default_analyses="pca")
            batch = run.call_args.args[2]
            self.assertEqual(batch.output, Path("project/analysis_results/pca"))
            self.assertTrue(batch.reuse_output)
            main(["--output", "chosen"], default_analyses="pca")
            self.assertEqual(run.call_args.args[2].output, Path("chosen"))
            self.assertFalse(run.call_args.args[2].reuse_output)
        with patch("mds.cli.run_distance_batch", return_value=0) as run:
            main([], base=Path("project"))
            self.assertTrue(run.call_args.args[1].reuse_output)
            self.assertEqual(run.call_args.args[1].output, Path("project/analysis_results/distance"))
