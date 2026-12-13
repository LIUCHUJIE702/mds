"""Export calculated results without reopening a trajectory."""
from pathlib import Path
import csv
import json
import numpy as np
from mds.core.results import DistanceResult, distance_distribution


def export_distance(result: DistanceResult, output: Path, bins: int = 50):
    """Write the legacy CSV/JSON schema into an existing output directory."""
    frames, times, distances = result.frames, result.times_ps, result.distances_A
    distribution = distance_distribution(result, bins)
    counts, edges, probability = distribution.counts, distribution.edges, distribution.probability
    np.savetxt(output / "distance_by_frame.csv", np.column_stack((frames, times, distances, distances / 10)),
               delimiter=",", header="frame,time_ps,distance_A,distance_nm", comments="",
               fmt=["%d", "%.6f", "%.10f", "%.10f"])
    np.savetxt(output / "distance_distribution.csv",
               np.column_stack((edges[:-1], edges[1:], counts, probability, probability / np.diff(edges))),
               delimiter=",", header="left_A,right_A,count,probability,density_per_A", comments="",
               fmt=["%.10f", "%.10f", "%d", "%.10f", "%.10f"])
    with (output / "residue_mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["region", "original_resid", "topology_resid", "resname", "segid", "atoms"])
        for residue in result.residue_mapping:
            writer.writerow([residue.region, residue.original_resid, residue.topology_resid,
                             residue.resname, residue.segid, residue.atoms])
    metadata = dict(result.metadata, bins=bins)
    (output / "statistics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
