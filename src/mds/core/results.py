"""Results own numerical data and identifiers, never live trajectory objects."""
from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ResidueMapping:
    region: int
    original_resid: int
    topology_resid: int
    resname: str
    segid: str
    atoms: int


@dataclass
class DistanceResult:
    frames: NDArray[np.int64]
    times_ps: NDArray[np.float64]
    distances_A: NDArray[np.float64]
    residue_mapping: tuple[ResidueMapping, ...]
    statistics: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Distribution:
    counts: NDArray[np.int64]
    edges: NDArray[np.float64]
    probability: NDArray[np.float64]

    @property
    def density(self):
        return self.probability / np.diff(self.edges)


def distance_distribution(result: DistanceResult, bins: int = 50) -> Distribution:
    if bins < 1:
        raise ValueError("Bins must be positive")
    counts, edges = np.histogram(result.distances_A, bins=bins)
    return Distribution(counts, edges, counts / len(result.distances_A))


@dataclass(frozen=True)
class AtomIdentity:
    index: int
    segid: str
    resid: int
    resname: str
    name: str


@dataclass
class CoordinateResult:
    coordinates_A: NDArray[np.float64]
    frames: NDArray[np.int64]
    times_ps: NDArray[np.float64]
    atoms: tuple[AtomIdentity, ...]
    metadata: dict[str, Any]


@dataclass
class RMSFResult:
    values_A: NDArray[np.float64]
    atoms: tuple[AtomIdentity, ...]
    metadata: dict[str, Any]


@dataclass
class PCAModel:
    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    explained_variance: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]
    atoms: tuple[AtomIdentity, ...]
    metadata: dict[str, Any]


@dataclass
class ProjectionResult:
    scores: NDArray[np.float64]
    frames: NDArray[np.int64]
    times_ps: NDArray[np.float64]
    metadata: dict[str, Any]


@dataclass
class FELResult:
    free_energy_kJ_mol: NDArray[np.float64]
    counts: NDArray[np.float64]
    xedges: NDArray[np.float64]
    yedges: NDArray[np.float64]
    metadata: dict[str, Any]
