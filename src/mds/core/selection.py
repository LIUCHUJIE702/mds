"""Protein region selection and original-to-topology residue mapping."""
import numpy as np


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

