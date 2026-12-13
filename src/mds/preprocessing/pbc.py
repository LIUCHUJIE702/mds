"""Bond-based protein PBC reconstruction, migrated from mds/batch_analysis.py."""


import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from MDAnalysis.lib.distances import minimize_vectors


def protein_bond_tree(protein):
    """Build a spanning forest once; avoid repeated fragment graph searches."""
    mapping = np.full(len(protein.universe.atoms), -1, dtype=int)
    mapping[protein.indices] = np.arange(len(protein))
    bonds = mapping[protein.bonds.indices]
    bonds = bonds[(bonds >= 0).all(axis=1)]
    if len(bonds) == 0:
        raise ValueError("Protein topology has no bonds for PBC reconstruction")
    edges = np.concatenate((bonds, bonds[:, ::-1]))
    graph = csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                       shape=(len(protein), len(protein)))
    count, labels = connected_components(graph, directed=False)
    children, parents = [], []
    for label in range(count):
        root = np.flatnonzero(labels == label)[0]
        order, predecessors = breadth_first_order(graph, root, directed=False)
        children.extend(order[1:])
        parents.extend(predecessors[order[1:]])
    return np.array(children, dtype=int), np.array(parents, dtype=int), count


def make_protein_whole(protein, tree, dimensions):
    children, parents, _ = tree
    xyz = protein.positions.astype(np.float64)
    displacement = xyz[children] - xyz[parents]
    minimum = minimize_vectors(displacement, dimensions)
    if np.allclose(displacement, minimum, atol=1e-5, rtol=0):
        return
    # Breadth-first ordering guarantees that the parent has already been rebuilt.
    for child, parent, vector in zip(children, parents, minimum):
        xyz[child] = xyz[parent] + vector
    protein.positions = xyz



class WholeProtein:
    """Prepare the bond tree once, then reconstruct one connected protein."""

    def __init__(self, protein):
        self.protein = protein
        self.tree = protein_bond_tree(protein)
        if self.tree[2] != 1:
            raise ValueError("Selected protein has multiple bonded fragments; intramolecular PBC reconstruction is ambiguous")

    def apply(self, dimensions):
        if dimensions is None or not np.isfinite(dimensions).all() or np.any(dimensions[:3] <= 0):
            raise ValueError("Invalid periodic box; use --no-unwrap only with already whole molecules")
        make_protein_whole(self.protein, self.tree, dimensions)
