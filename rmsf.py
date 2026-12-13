"""Compatibility adapter for pre-aligned coordinates and RMSF batch execution."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
from mds.analyses.rmsf import calculate_rmsf
from mds.core.arrays import coordinate_result
from mds.io.conformational import export_rmsf


def analyze(coords, atoms, output):
    from mds.plotting.conformational import plot_rmsf
    result = calculate_rmsf(coordinate_result(coords, atoms=atoms))
    export_rmsf(result, Path(output))
    plot_rmsf(result, Path(output) / "rmsf_ca.png")
    return float(result.values_A.mean()), float(result.values_A.max())


def main(argv=None):
    from mds.cli import main as cli_main
    return cli_main(argv, base=BASE, default_analyses="rmsf")


if __name__ == "__main__":
    raise SystemExit(main())
