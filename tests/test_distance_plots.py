from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from plot_distance_distributions import read_distances, describe, distribution, main, condition_style, filename


class DistancePlotTests(unittest.TestCase):
    def test_original_color_mapping_and_flat_filename(self):
        self.assertEqual(condition_style('WT/300K/202611')[0], '#32688E')
        self.assertEqual(condition_style('WT/318K/202611')[0], '#C46B3B')
        self.assertEqual(condition_style('RL/300K/202611')[0], '#539579')
        name = filename('com_distribution','2375-2387＆2418-2436','RL/300K/202611','try1')
        self.assertIn('2375-2387', name)
        self.assertIn('RL_300K', name)
        self.assertNotIn('/', name)
    def test_named_column_single_frame_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("distance_nm,distance_A,frame\n99,4,0\n", encoding="utf-8-sig")
            np.testing.assert_array_equal(read_distances(path), [4.])
            self.assertIsNone(describe(read_distances(path))["sample_variance_A2"])
            for data in ("frame\n0\n", "distance_A\n", "distance_A\nnan\n", "distance_A\n-1\n"):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_distances(path)

    def test_distribution_normalization_and_variances(self):
        values = np.array([2., 4., 6.])
        stats = describe(values)
        self.assertEqual(stats["mean_A"], 4.)
        self.assertAlmostEqual(stats["variance_A2"], 8/3)
        self.assertEqual(stats["sample_variance_A2"], 4.)
        table = distribution(values, np.linspace(2, 6, 5))
        self.assertAlmostEqual(float(np.sum(table[:, 4] * (table[:, 1]-table[:, 0]))), 1.)

    def test_recursive_grouping_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "input", Path(directory) / "output"
            for condition, run, values in [("WT/300K/202611", "try1", [1, 3]),
                                            ("WT/300K/202611", "try2", [5]),
                                            ("WT/300K/202607", "try1", [7])]:
                path = root / "pair" / condition / run / "distance_by_frame.csv"
                path.parent.mkdir(parents=True)
                path.write_text("distance_A\n" + "\n".join(map(str, values)) + "\n", encoding="utf-8")
            before = {p: p.read_bytes() for p in root.rglob("*.csv")}
            with patch("plot_distance_distributions.plot_distribution") as plot, patch("plot_distance_distributions.plot_runs"):
                self.assertEqual(main(["--input", str(root), "--output", str(output)]), 0)
                self.assertEqual(plot.call_count, 4)
                self.assertEqual(main(["--input", str(root), "--output", str(output)]), 0)
            import csv
            with (output / "condition_summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            row = next(r for r in rows if r["condition"].endswith("202611"))
            self.assertEqual(int(row["n_frames"]), 3)
            self.assertEqual(float(row["mean_A"]), 3.)
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*.csv")})
