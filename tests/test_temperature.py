from pathlib import Path
import unittest
from mds.core.temperature import infer_temperature


class TemperatureTests(unittest.TestCase):
    def test_directory_and_filename_labels(self):
        self.assertEqual(infer_temperature(Path("data/WT/318K/202607/WTwarm-318_try1.xtc")), 318)
        self.assertEqual(infer_temperature(Path("data/RL/300K/RL-300K_try1.xtc")), 300)
        self.assertEqual(infer_temperature(Path("data/test_298.15K_try1.xtc")), 298.15)

    def test_missing_conflicting_and_invalid_labels(self):
        for path in ("data/test.xtc", "data/300K/test_318K.xtc", "data/0K/test.xtc"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "--temperature"):
                infer_temperature(Path(path))
