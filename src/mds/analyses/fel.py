"""Histogram-based relative free energy of two collective variables."""
import numpy as np
from mds.config import FELConfig
from mds.core.results import FELResult


def calculate_fel(features, config: FELConfig, *, metadata=None, weights=None) -> FELResult:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("FEL requires finite, nonempty (frames, 2) features")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(values),) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Weights must be finite, nonnegative and have positive sum")
    counts, xedges, yedges = np.histogram2d(*values.T, bins=config.bins, weights=weights)
    energy = np.full(counts.shape, np.nan)
    occupied = counts > 0
    energy[occupied] = -0.008314462618 * config.temperature * np.log(counts[occupied] / counts.max())
    details = dict(metadata or {})
    details.update(temperature_K=config.temperature, bins=config.bins, frames=len(values),
                   energy_unit="kJ/mol", zero_counts="NaN; unsampled", weighted=weights is not None,
                   definition="-RT ln(count / max_count); equal-width 2D bins",
                   interpretation="Projected relative free energy; equilibrium sampling or appropriate weights required")
    return FELResult(energy, counts, xedges, yedges, details)
