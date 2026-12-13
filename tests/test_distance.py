"""Small physical examples independent of the project's production trajectories."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np

from mds.analyses.distance import calculate_distance
from mds.config import BatchConfig, DistanceConfig, FrameRange
from mds.core.results import distance_distribution
from mds.core.trajectory import AnalysisContext
from mds.io.export import export_distance
from mds.plotting.distance import plot_distance
from mds.runner import run_distance_batch


def protein(bonded=False):
    universe = mda.Universe.empty(4, n_residues=2, atom_resindex=[0, 0, 1, 1], trajectory=True)
    for name, values in {
        "names": ["CA", "CB", "CA", "CB"], "resnames": ["ALA", "ALA"],
        "resids": [1, 2], "segids": ["A"], "masses": [1., 3., 1., 3.],
    }.items():
        universe.add_TopologyAttr(name, values)
    if bonded:
        universe.add_TopologyAttr("bonds", [(0, 1), (1, 2), (2, 3)])
    # COMs at 1.5 and 5.5, then 1.5 and 7.5: distances 4 and 6 A.
    xyz = np.array([[[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0]],
                    [[0, 0, 0], [2, 0, 0], [6, 0, 0], [8, 0, 0]]], dtype=np.float32)
    universe.load_new(xyz, order="fac", dt=2.)
    return universe


def calculate(universe, **kwargs):
    config = DistanceConfig(region1=(101, 101), region2=(102, 102),
                            first_residue=101, **kwargs)
    return calculate_distance(AnalysisContext(universe, config.frames), config)


class DistanceTests(unittest.TestCase):
    def test_mass_weighted_distance_without_bonds(self):
        result = calculate(protein(), make_whole=False)
        np.testing.assert_allclose(result.distances_A, [4., 6.])
        np.testing.assert_allclose(result.times_ps, [0., 2.])
        self.assertEqual(result.statistics["mean_A"], 5.)
        self.assertEqual(result.statistics["variance_A2"], 1.)
        self.assertEqual(result.statistics["sample_variance_A2"], 2.)
        self.assertEqual(result.residue_mapping[0].original_resid, 101)
        self.assertEqual(result.residue_mapping[0].topology_resid, 1)

    def test_periodic_reconstruction(self):
        universe = protein(bonded=True)
        universe.load_new(np.array([[[9, 0, 0], [1, 0, 0], [3, 0, 0], [5, 0, 0]]], dtype=np.float32))
        universe.dimensions = [10, 10, 10, 90, 90, 90]
        result = calculate(universe)
        np.testing.assert_allclose(result.distances_A, [4.], atol=1e-5)
        self.assertIsNone(result.statistics["sample_variance_A2"])

    def test_bad_box_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid periodic box"):
            calculate(protein(bonded=True))

    def test_disconnected_protein_rejected(self):
        universe = protein()
        universe.add_TopologyAttr("bonds", [(0, 1), (2, 3)])
        with self.assertRaisesRegex(ValueError, "multiple bonded fragments"):
            calculate(universe)

    def test_frame_selection(self):
        result = calculate(protein(), make_whole=False, frames=FrameRange(1, 2))
        np.testing.assert_array_equal(result.frames, [1])
        np.testing.assert_allclose(result.distances_A, [6.])
        with self.assertRaisesRegex(ValueError, "No frames"):
            calculate(protein(), make_whole=False, frames=FrameRange(10))

    def test_invalid_selection_and_mass(self):
        universe = protein()
        universe.atoms.masses = [1, 0, 1, 1]
        with self.assertRaisesRegex(ValueError, "positive masses"):
            calculate(universe, make_whole=False)
        universe = protein()
        universe.residues.resids = [1, 3]
        with self.assertRaisesRegex(ValueError, "not consecutive"):
            calculate(universe, make_whole=False)

    def test_export_works_after_reader_closed(self):
        universe = protein()
        result = calculate(universe, make_whole=False)
        universe.trajectory.close()
        distribution = distance_distribution(result, bins=2)
        self.assertAlmostEqual(float(np.sum(distribution.density * np.diff(distribution.edges))), 1.)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_distance(result, output, bins=2)
            data = np.loadtxt(output / "distance_by_frame.csv", delimiter=",", skiprows=1)
            np.testing.assert_allclose(data[:, 3], [.4, .6])
            metadata = json.loads((output / "statistics.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["bins"], 2)
            self.assertEqual(metadata["units"]["time"], "ps")
            plot_distance(result, output / "distance.png", bins=2)
            self.assertGreater((output / "distance.png").stat().st_size, 1000)

    def test_batch_continues_after_failure_and_protects_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "a.xtc").touch()  # Missing TPR, before valid trajectory.
            universe = protein()
            universe.atoms.write(str(data / "b.pdb"))
            # runner expects same-stem TPR; patch only the file format loader.
            (data / "b.tpr").touch()
            with mda.Writer(str(data / "b.xtc"), n_atoms=4) as writer:
                for ts in universe.trajectory:
                    writer.write(universe.atoms)
            real_universe = mda.Universe

            def load(topology, trajectory):
                return real_universe(str(data / "b.pdb"), trajectory)

            config = DistanceConfig((101, 101), (102, 102), 101, make_whole=False)
            batch = BatchConfig(data, root / "results", plot=False)
            with patch("mds.core.trajectory.mda.Universe", side_effect=load):
                self.assertEqual(run_distance_batch(config, batch), 1)
            run = batch.output / "101-101＆102-102"
            self.assertTrue((run / "a" / "error.log").exists())
            self.assertTrue((run / "b" / "distance_by_frame.csv").exists())
            self.assertFalse((run / "b" / "distance_distribution.png").exists())
            with self.assertRaises(FileExistsError):
                run_distance_batch(config, batch)


if __name__ == "__main__":
    unittest.main()
