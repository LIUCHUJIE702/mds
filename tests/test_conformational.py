"""Numerical and integration checks for aligned RMSF, PCA and FEL."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import MDAnalysis as mda
import numpy as np

from mds.config import CoordinateConfig, FELConfig, FrameRange, DistanceConfig, BatchConfig
from mds.core.arrays import coordinate_result
from mds.core.trajectory import AnalysisContext
from mds.preprocessing.alignment import collect_aligned_coordinates
from mds.analyses.rmsf import calculate_rmsf
from mds.analyses.pca import fit_pca, project_pca
from mds.analyses.fel import calculate_fel
from mds.io.conformational import export_rmsf, export_pca, export_fel, load_pca_model
from mds.plotting.conformational import plot_rmsf, plot_pca, plot_fel
from mds.cli import main
from mds.runner import run_analysis_batch


def universe_from_coordinates(coords):
    count = coords.shape[1]
    universe = mda.Universe.empty(count, n_residues=count, atom_resindex=np.arange(count), trajectory=True)
    for name, values in {"names": ["CA"] * count, "resnames": ["ALA"] * count,
                         "resids": np.arange(1, count+1), "segids": ["A"]}.items():
        universe.add_TopologyAttr(name, values)
    universe.load_new(np.asarray(coords, dtype=np.float32), order="fac", dt=2.)
    return universe


def random_data():
    coords = np.random.default_rng(42).normal(size=(20, 4, 3))
    return coordinate_result(coords)


class ConformationalTests(unittest.TestCase):
    def test_rigid_motion_is_removed(self):
        xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        universe = universe_from_coordinates(np.array([xyz, xyz @ rotation + 10]))
        data = collect_aligned_coordinates(AnalysisContext(universe), CoordinateConfig(make_whole=False))
        np.testing.assert_allclose(data.coordinates_A[0], data.coordinates_A[1], atol=1e-10)
        np.testing.assert_allclose(calculate_rmsf(data).values_A, 0, atol=1e-10)

    def test_known_rmsf(self):
        data = coordinate_result(np.array([[[0., 0, 0]], [[2., 0, 0]]]))
        np.testing.assert_allclose(calculate_rmsf(data).values_A, [1.])

    def test_pca_against_covariance_eigenvalues(self):
        data = random_data()
        model = fit_pca(data)
        matrix = data.coordinates_A.reshape(20, -1)
        expected = np.linalg.eigvalsh(np.cov(matrix, rowvar=False))[::-1][:2]
        np.testing.assert_allclose(model.explained_variance, expected, rtol=1e-8)
        projection = project_pca(data, model)
        np.testing.assert_allclose(projection.scores.mean(axis=0), 0, atol=1e-14)
        np.testing.assert_allclose(np.var(projection.scores, axis=0, ddof=1), expected, rtol=1e-8)

    def test_model_roundtrip_and_identity_checks(self):
        data = random_data()
        model = fit_pca(data)
        projection = project_pca(data, model)
        with tempfile.TemporaryDirectory() as directory:
            export_pca(model, projection, Path(directory))
            loaded = load_pca_model(Path(directory) / "pca_model.npz")
        np.testing.assert_allclose(project_pca(data, loaded).scores, projection.scores)
        with self.assertRaisesRegex(ValueError, "identities"):
            project_pca(replace(data, atoms=data.atoms[::-1]), model)
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            project_pca(replace(data, metadata={"alignment": "different"}), model)

    def test_projection_on_shared_alignment_reference(self):
        xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        coords = np.array([xyz, xyz + [[0, 0, 0], [.1, 0, 0], [0, .2, 0], [0, 0, .3]], xyz * 1.2])
        config = CoordinateConfig(make_whole=False)
        first = collect_aligned_coordinates(AnalysisContext(universe_from_coordinates(coords)), config)
        model = fit_pca(first)
        second = collect_aligned_coordinates(AnalysisContext(universe_from_coordinates(coords[::-1])), config,
                                             reference_metadata=model.metadata)
        scores = project_pca(second, model).scores
        np.testing.assert_allclose(scores, project_pca(first, model).scores[::-1], atol=1e-12)

    def test_fel_formula_zero_counts_and_weights(self):
        features = np.array([[0., 0], [0, 0], [1, 1]])
        result = calculate_fel(features, FELConfig(300, 2))
        self.assertEqual(result.free_energy_kJ_mol[0, 0], 0)
        self.assertTrue(np.isnan(result.free_energy_kJ_mol[0, 1]))
        self.assertAlmostEqual(result.free_energy_kJ_mol[1, 1], .008314462618 * 300 * np.log(2))
        weighted = calculate_fel(features, FELConfig(300, 2), weights=[1, 1, 2])
        self.assertEqual(weighted.free_energy_kJ_mol[1, 1], 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            FELConfig(float("nan"))
        with self.assertRaises(ValueError):
            calculate_fel([[float("nan"), 1]], FELConfig(300))
        with self.assertRaises(ValueError):
            calculate_fel([[0, 0]], FELConfig(300), weights=[-1])
        with self.assertRaises(ValueError):
            fit_pca(coordinate_result(np.ones((3, 4, 3))))
        with self.assertRaises(ValueError):
            fit_pca(coordinate_result(np.ones((1, 4, 3))))
        universe = universe_from_coordinates(random_data().coordinates_A)
        with self.assertRaisesRegex(ValueError, "MiB"):
            collect_aligned_coordinates(AnalysisContext(universe), CoordinateConfig(make_whole=False, max_coordinate_mb=.0001))

    def test_export_and_render_all(self):
        data = random_data()
        rmsf = calculate_rmsf(data)
        model = fit_pca(data)
        projection = project_pca(data, model)
        fel = calculate_fel(projection.scores, FELConfig(300, 5))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_rmsf(rmsf, output)
            export_pca(model, projection, output)
            export_fel(fel, output)
            plot_rmsf(rmsf, output / "rmsf.png")
            plot_pca(projection, output / "pca.png")
            plot_fel(fel, output / "fel.png")
            for name in ("rmsf.png", "pca.png", "fel.png"):
                self.assertGreater((output / name).stat().st_size, 1000)
            with np.load(output / "fel_grid.npz") as grid:
                self.assertEqual(grid["counts"].sum(), len(data.frames))

    def test_cli_temperature_auto_and_explicit_dispatch(self):
        with patch("mds.cli.run_analysis_batch", return_value=0) as run:
            self.assertEqual(main(["--analyses", "fel"]), 0)
            self.assertIsNone(run.call_args.args[4])
        with patch("mds.cli.run_analysis_batch", return_value=0) as run:
            self.assertEqual(main(["--analyses", "rmsf,pca,fes", "--temperature", "310"]), 0)
        self.assertEqual(run.call_args.args[3], ("rmsf", "pca", "fel"))
        self.assertEqual(run.call_args.args[4].temperature, 310)

    def test_batch_dependency_shared_coordinates_and_failure_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            for name in ("a.xtc", "b.xtc", "b.tpr"):
                (data / name).touch()
            universe = universe_from_coordinates(random_data().coordinates_A)
            batch = BatchConfig(data, root / "out", plot=False)
            from mds.preprocessing.alignment import collect_aligned_coordinates as collect
            with patch("mds.core.trajectory.mda.Universe", return_value=universe), patch(
                    "mds.preprocessing.alignment.collect_aligned_coordinates", wraps=collect) as wrapped:
                status = run_analysis_batch(DistanceConfig(), CoordinateConfig(make_whole=False), batch,
                                            ("rmsf", "fel"), FELConfig(300, 5))
            self.assertEqual(status, 1)
            self.assertEqual(wrapped.call_count, 1)
            self.assertTrue((root / "out/b/pca_projection.dat").exists())
            self.assertTrue((root / "out/b/rmsf_ca.csv").exists())
            self.assertTrue((root / "out/b/fel_grid.npz").exists())
            self.assertTrue((root / "out/a/error.log").exists())
            self.assertFalse(list((root / "out").rglob("*.png")))
            with self.assertRaises(FileExistsError):
                run_analysis_batch(DistanceConfig(), CoordinateConfig(), batch, ("pca",))


if __name__ == "__main__":
    unittest.main()
