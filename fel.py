"""Compatibility adapter for histogram FEL and PCA-dependent batch execution."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))
from mds.analyses.fel import calculate_fel
from mds.config import FELConfig
from mds.io.conformational import export_fel


def analyze(projection, temperature, bins, output):
    from mds.plotting.conformational import plot_fel
    result = calculate_fel(projection, FELConfig(temperature, bins),
                           metadata={"x_label": "PC1 (Å)", "y_label": "PC2 (Å)"})
    export_fel(result, Path(output))
    plot_fel(result, Path(output) / "FEL_PC1_PC2.png")


def main(argv=None):
    from mds.cli import main as cli_main
    return cli_main(argv, base=BASE, default_analyses="fel")


if __name__ == "__main__":
    raise SystemExit(main())
