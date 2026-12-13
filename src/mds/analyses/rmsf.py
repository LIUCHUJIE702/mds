"""RMSF about mean positions of already aligned coordinates."""
import numpy as np
from mds.core.results import CoordinateResult, RMSFResult


def calculate_rmsf(data: CoordinateResult) -> RMSFResult:
    coords = np.asarray(data.coordinates_A, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[1:] != (len(data.atoms), 3) or not len(coords):
        raise ValueError("Expected nonempty (frames, atoms, 3) coordinates")
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates")
    values = np.sqrt(np.var(coords, axis=0, dtype=np.float64).sum(axis=1))
    return RMSFResult(values, data.atoms, dict(data.metadata, definition="sqrt(sum coordinate population variances); ddof=0"))
