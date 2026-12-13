"""Mass-weighted intramolecular COM distance; no file or plotting side effects."""
import numpy as np
import MDAnalysis as mda
from mds.config import DistanceConfig
from mds.core.trajectory import AnalysisContext
from mds.core.selection import select_regions
from mds.core.results import DistanceResult, ResidueMapping
from mds.preprocessing.pbc import WholeProtein


def statistics(distances):
    return {"mean_A": float(np.mean(distances)),
            "variance_A2": float(np.var(distances, ddof=0)),
            "sample_variance_A2": float(np.var(distances, ddof=1)) if len(distances) > 1 else None,
            "std_A": float(np.std(distances, ddof=0)),
            "min_A": float(np.min(distances)), "max_A": float(np.max(distances))}


def calculate_distance(context: AnalysisContext, config: DistanceConfig) -> DistanceResult:
    universe = context.universe
    if context.frames != config.frames:
        raise ValueError("Context and analysis frame ranges must agree")
    protein, groups, offset = select_regions(universe, config.region1, config.region2,
                                             config.first_residue, config.segid)
    transforms = (WholeProtein(protein),) if config.make_whole else ()
    frames = np.asarray(context.frames.indices(len(universe.trajectory)), dtype=np.int64)
    weights = [a.masses.astype(np.float64) / a.masses.sum() for a in groups]
    distances, times = np.empty(len(frames)), np.empty(len(frames))
    for i, (_, ts) in enumerate(context.iter_frames(transforms)):
        centers = [np.sum(a.positions.astype(np.float64) * w[:, None], axis=0)
                   for a, w in zip(groups, weights)]
        distances[i] = np.linalg.norm(centers[1] - centers[0])
        times[i] = ts.time
    if not np.isfinite(distances).all():
        raise ValueError("Non-finite COM distances")
    stats = statistics(distances)
    stats.update(frames=len(frames), region1_atoms=len(groups[0]), region2_atoms=len(groups[1]),
                 region1_topology=f"{config.region1[0]-offset}-{config.region1[1]-offset}",
                 region2_topology=f"{config.region2[0]-offset}-{config.region2[1]-offset}")
    metadata = dict(stats, region1=config.region1, region2=config.region2, first_residue=config.first_residue,
                    first_resname=protein.residues[0].resname, residue_offset=offset,
                    segid=protein.segments[0].segid, selection="all atoms in selected protein residues",
                    center="mass weighted", variance_definition="population variance, ddof=0; also sample variance ddof=1",
                    pbc="whole bonded protein then direct COM distance; no minimum-image COM shortcut" if config.make_whole else "input assumed whole",
                    start=context.frames.start, stop=context.frames.stop, step=context.frames.step,
                    mdanalysis_version=mda.__version__,
                    note="Residue offset assumes consecutive original numbering, with no missing internal residues. Frames are equally weighted and may be temporally correlated.")
    metadata.update(source=dict(context.source), units={"distance": "angstrom", "time": "ps"},
                    atom_indices=[group.indices.tolist() for group in groups],
                    numpy_version=np.__version__, alignment="none; distance is rigid-body invariant")
    mapping = tuple(
        ResidueMapping(number, int(residue.resid + offset), int(residue.resid),
                       str(residue.resname), str(residue.segid), len(residue.atoms))
        for number, atoms in enumerate(groups, 1) for residue in atoms.residues
    )
    return DistanceResult(frames, times, distances, mapping, stats, metadata)
