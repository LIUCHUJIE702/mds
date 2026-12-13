"""Compatibility adapter; use mds.analyses.pca for numerical calculations."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
from mds.analyses.pca import fit_pca, project_pca
from mds.core.arrays import coordinate_result
from mds.io.conformational import export_pca


def analyze(coords, frames, times, output):
    from mds.plotting.conformational import plot_pca
    data = coordinate_result(coords, frames=frames, times=times)
    model = fit_pca(data)
    projection = project_pca(data, model)
    export_pca(model, projection, Path(output))
    plot_pca(projection, Path(output) / "pca_pc1_pc2.png")
    return projection.scores, model.explained_variance_ratio


def main(argv=None):
    from mds.cli import main as cli_main
    return cli_main(argv, base=BASE, default_analyses="pca")


if __name__ == "__main__":
    raise SystemExit(main())
