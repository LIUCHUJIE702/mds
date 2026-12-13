"""Compatibility entry point for the original distance-analysis script."""
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
if str(BASE / "src") not in sys.path:
    sys.path.insert(0, str(BASE / "src"))

from mds.cli import main as _main
from mds.core.selection import select_regions
from mds.analyses.distance import calculate_distance, statistics
from mds.config import DistanceConfig, FrameRange
from mds.core.trajectory import AnalysisContext
from mds.io.export import export_distance


def analyze(universe, args, output):
    """Legacy adapter; new callers should use calculate_distance()."""
    config = DistanceConfig(tuple(args.region1), tuple(args.region2), args.first_residue,
                            args.segid, FrameRange(args.start, args.stop, args.step), not args.no_unwrap)
    result = calculate_distance(AnalysisContext(universe, config.frames), config)
    export_distance(result, output, args.bins)
    if not getattr(args, "no_plot", False):
        from mds.plotting.distance import plot_distance
        plot_distance(result, output / "distance_distribution.png", args.bins)
    return result.statistics


def main(argv=None):
    return _main(argv, base=BASE)


if __name__ == "__main__":
    raise SystemExit(main())
