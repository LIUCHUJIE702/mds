"""Command-line adapter for distance, RMSF, PCA and FEL workflows."""
from pathlib import Path
import argparse
from mds.config import BatchConfig, DistanceConfig, FrameRange, CoordinateConfig, FELConfig
from mds.runner import run_distance_batch, run_analysis_batch


def main(argv=None, *, base=None, default_analyses="distance"):
    base = Path.cwd() if base is None else Path(base)
    parser = argparse.ArgumentParser(description="Batch MD analysis: distance, RMSF, PCA and free energy landscape.")
    parser.add_argument("--analyses", default=default_analyses,
                        help="Comma-separated distance,rmsf,pca,fel (fes alias), or all; default: %(default)s")
    parser.add_argument("--region1", nargs=2, type=int, default=[2375, 2387], metavar=("START", "END"))
    parser.add_argument("--region2", nargs=2, type=int, default=[2417, 2435], metavar=("START", "END"))
    parser.add_argument("--first-residue", type=int, default=2143, help="Original number of the first protein residue")
    parser.add_argument("--segid", help="Exact topology segment ID, required if multiple segments")
    parser.add_argument("--data", type=Path, default=base / "data")
    parser.add_argument("--output", type=Path, help="Explicit output directory; must be new. Default method directories are reused on subsequent runs.")
    parser.add_argument("--match", default="")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--no-unwrap", action="store_true")
    parser.add_argument("--no-plot", action="store_true", help="Export numerical results without rendering figures")
    parser.add_argument("--selection", default="protein and name CA", help="Atoms for RMSF/PCA")
    parser.add_argument("--fit-selection", default="protein and name CA", help="Atoms for alignment")
    parser.add_argument("--temperature", type=float, help="FEL temperature in kelvin; otherwise inferred for each trajectory from labels such as 300K")
    parser.add_argument("--max-coordinate-mb", type=float, default=1024., help="Limit on aligned-coordinate array in MiB; PCA needs additional working memory")
    args = parser.parse_args(argv)
    analyses = tuple(dict.fromkeys("fel" if name.strip().lower() == "fes" else name.strip().lower()
                                  for name in args.analyses.split(",")))
    if analyses == ("all",):
        analyses = ("distance", "rmsf", "pca", "fel")
    if not analyses or set(analyses) - {"distance", "rmsf", "pca", "fel"}:
        parser.error("--analyses must contain distance,rmsf,pca,fel (or all)")
    if any(a > b for a, b in (args.region1, args.region2)):
        parser.error("Region start must not exceed end (both ends inclusive)")
    if args.start < 0 or args.step < 1 or args.bins < 1 or (args.stop is not None and args.stop <= args.start):
        parser.error("Invalid frame range, step, or bins")
    config = DistanceConfig(tuple(args.region1), tuple(args.region2), args.first_residue,
                            args.segid, FrameRange(args.start, args.stop, args.step), not args.no_unwrap)
    try:
        default_output = base / "analysis_results" / "_".join(sorted(analyses))
        batch = BatchConfig(args.data, args.output or default_output, args.match, args.bins,
                            not args.no_plot, reuse_output=args.output is None)
        if analyses == ("distance",):
            return run_distance_batch(config, batch)
        coordinates = CoordinateConfig(args.selection, args.fit_selection, args.segid, not args.no_unwrap, args.max_coordinate_mb)
        fel = FELConfig(args.temperature, args.bins) if "fel" in analyses and args.temperature is not None else None
        return run_analysis_batch(config, coordinates, batch, analyses, fel)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
