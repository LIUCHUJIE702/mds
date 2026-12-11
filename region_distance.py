"""Batch mass-weighted COM distance between two residue regions."""
from pathlib import Path
import argparse
import csv
import json
import traceback

BASE = Path(__file__).resolve().parent

import numpy as np
import MDAnalysis as mda
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from protein_pbc import protein_bond_tree, make_protein_whole


def select_regions(universe, region1, region2, first_residue, segid=None):
    protein = universe.select_atoms("protein")
    if segid is not None:
        protein = protein[protein.segids == segid]
    residues = protein.residues
    if not len(residues):
        raise ValueError("No protein residues selected")
    if len(protein.segments) != 1:
        raise ValueError("Multiple protein segments: specify --segid to identify the intended chain")
    topology_ids = np.asarray(residues.resids, dtype=int)
    if not np.all(np.diff(topology_ids) == 1):
        raise ValueError("Topology residue IDs are not consecutive; a custom sequence mapping is needed")
    offset = first_residue - int(topology_ids[0])
    mapped_ids = topology_ids + offset
    groups = []
    for start, stop in (region1, region2):
        mask = (mapped_ids >= start) & (mapped_ids <= stop)
        if int(mask.sum()) != stop - start + 1:
            raise ValueError(f"Region {start}-{stop} is not fully present; mapped range is {mapped_ids[0]}-{mapped_ids[-1]}")
        atoms = residues[mask].atoms
        masses = atoms.masses.astype(np.float64)
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("All selected atoms must have finite, positive masses for COM calculation")
        groups.append(atoms)
    return protein, groups, offset


def statistics(distances):
    return {"mean_A": float(np.mean(distances)),
            "variance_A2": float(np.var(distances, ddof=0)),
            "sample_variance_A2": float(np.var(distances, ddof=1)) if len(distances) > 1 else None,
            "std_A": float(np.std(distances, ddof=0)),
            "min_A": float(np.min(distances)), "max_A": float(np.max(distances))}


def analyze(universe, args, output):
    protein, groups, offset = select_regions(universe, args.region1, args.region2,
                                             args.first_residue, args.segid)
    tree = protein_bond_tree(protein)
    if tree[2] != 1:
        raise ValueError("Selected protein has multiple bonded fragments; intramolecular PBC reconstruction is ambiguous")
    frames = np.arange(len(universe.trajectory))[slice(args.start, args.stop, args.step)]
    if not len(frames):
        raise ValueError("No frames in requested range")
    weights = [a.masses.astype(np.float64) / a.masses.sum() for a in groups]
    distances, times = np.empty(len(frames)), np.empty(len(frames))
    for i, frame in enumerate(frames):
        ts = universe.trajectory[int(frame)]
        if not args.no_unwrap:
            if ts.dimensions is None or not np.isfinite(ts.dimensions).all() or np.any(ts.dimensions[:3] <= 0):
                raise ValueError("Invalid periodic box; use --no-unwrap only with already whole molecules")
            make_protein_whole(protein, tree, ts.dimensions)
        centers = [np.sum(a.positions.astype(np.float64) * w[:, None], axis=0)
                   for a, w in zip(groups, weights)]
        distances[i] = np.linalg.norm(centers[1] - centers[0])
        times[i] = ts.time
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite COM distances")
    stats = statistics(distances)
    stats.update(frames=len(frames), region1_atoms=len(groups[0]), region2_atoms=len(groups[1]),
                 region1_topology=f"{args.region1[0]-offset}-{args.region1[1]-offset}",
                 region2_topology=f"{args.region2[0]-offset}-{args.region2[1]-offset}")
    np.savetxt(output / "distance_by_frame.csv", np.column_stack((frames, times, distances, distances / 10)),
               delimiter=",", header="frame,time_ps,distance_A,distance_nm", comments="",
               fmt=["%d", "%.6f", "%.10f", "%.10f"])
    counts, edges = np.histogram(distances, bins=args.bins)
    probability = counts / len(distances)
    np.savetxt(output / "distance_distribution.csv",
               np.column_stack((edges[:-1], edges[1:], counts, probability, probability / np.diff(edges))),
               delimiter=",", header="left_A,right_A,count,probability,density_per_A", comments="",
               fmt=["%.10f", "%.10f", "%d", "%.10f", "%.10f"])
    with (output / "residue_mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "original_resid", "topology_resid", "resname", "segid", "atoms"])
        for number, atoms in enumerate(groups, 1):
            for residue in atoms.residues:
                writer.writerow([number, residue.resid + offset, residue.resid, residue.resname,
                                 residue.segid, len(residue.atoms)])
    label = f"{args.region1[0]}–{args.region1[1]} vs {args.region2[0]}–{args.region2[1]}"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(times / 1000, distances, linewidth=.7)
    axes[0].axhline(stats["mean_A"], color="tab:red", linestyle="--", label="Mean")
    axes[0].set(xlabel="Time (ns)", ylabel="COM distance (Å)")
    axes[0].legend()
    axes[1].stairs(probability / np.diff(edges), edges, fill=True, alpha=.7)
    axes[1].axvline(stats["mean_A"], color="tab:red", linestyle="--")
    axes[1].set(xlabel="COM distance (Å)", ylabel="Probability density (Å⁻¹)",
                title=f"Mean = {stats['mean_A']:.3f} Å; variance = {stats['variance_A2']:.3f} Å²")
    fig.suptitle(f"Mass-weighted region distance: {label}")
    fig.tight_layout()
    fig.savefig(output / "distance_distribution.png", dpi=180)
    plt.close(fig)
    metadata = dict(stats, region1=args.region1, region2=args.region2, first_residue=args.first_residue,
                    first_resname=protein.residues[0].resname, residue_offset=offset,
                    segid=protein.segments[0].segid, selection="all atoms in selected protein residues",
                    center="mass weighted", variance_definition="population variance, ddof=0; also sample variance ddof=1",
                    pbc="whole bonded protein then direct COM distance; no minimum-image COM shortcut" if not args.no_unwrap else "input assumed whole",
                    start=args.start, stop=args.stop, step=args.step, bins=args.bins,
                    mdanalysis_version=mda.__version__,
                    note="Residue offset assumes consecutive original numbering, with no missing internal residues. Frames are equally weighted and may be temporally correlated.")
    (output / "statistics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region1", nargs=2, type=int, default=[2375, 2387], metavar=("START", "END"))
    parser.add_argument("--region2", nargs=2, type=int, default=[2417, 2435], metavar=("START", "END"))
    parser.add_argument("--first-residue", type=int, default=2143, help="Original number of the first protein residue")
    parser.add_argument("--segid", help="Exact topology segment ID, required if multiple segments")
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--output", type=Path, default=BASE / "distance_results")
    parser.add_argument("--match", default="")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--no-unwrap", action="store_true")
    args = parser.parse_args()
    if any(a > b for a, b in (args.region1, args.region2)):
        parser.error("Region start must not exceed end (both ends inclusive)")
    if args.start < 0 or args.step < 1 or args.bins < 1 or (args.stop is not None and args.stop <= args.start):
        parser.error("Invalid frame range, step, or bins")
    root = args.data.resolve()
    if not root.is_dir():
        parser.error(f"Data directory missing: {root}")
    inputs = sorted(p for p in root.rglob("*.xtc") if args.match.lower() in str(p.relative_to(root)).lower())
    if not inputs:
        parser.error("No matching XTC files")
    run = args.output.resolve() / f"{args.region1[0]}-{args.region1[1]}＆{args.region2[0]}-{args.region2[1]}"
    run.mkdir(parents=True, exist_ok=False)
    print(f"Output: {run}", flush=True)
    fields = ["trajectory", "status", "region1", "region2", "frames", "mean_A", "variance_A2",
              "sample_variance_A2", "std_A", "min_A", "max_A", "region1_atoms", "region2_atoms",
              "region1_topology", "region2_topology", "error"]
    failed = 0
    with (run / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for index, trajectory in enumerate(inputs, 1):
            relative = trajectory.relative_to(root)
            output = run / relative.parent / trajectory.stem
            output.mkdir(parents=True)
            row = dict(trajectory=str(relative), status="failed",
                       region1="-".join(map(str, args.region1)), region2="-".join(map(str, args.region2)))
            universe = None
            print(f"[{index}/{len(inputs)}] {relative}", flush=True)
            try:
                topology = trajectory.with_suffix(".tpr")
                if not topology.is_file():
                    raise FileNotFoundError(f"Missing topology: {topology}")
                universe = mda.Universe(str(topology), str(trajectory))
                row.update(analyze(universe, args, output))
                row["status"] = "ok"
                print(f"  {row['frames']} frames; mean={row['mean_A']:.4f} A; variance={row['variance_A2']:.4f} A^2", flush=True)
            except Exception as exc:
                failed += 1
                row["error"] = str(exc)
                (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  FAILED: {exc}", flush=True)
            finally:
                if universe is not None:
                    universe.trajectory.close()
            writer.writerow(row)
            f.flush()
    print(f"Completed: {len(inputs)-failed} succeeded, {failed} failed. Summary: {run / 'summary.csv'}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
