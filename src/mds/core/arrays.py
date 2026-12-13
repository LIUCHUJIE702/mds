"""Validate external pre-aligned arrays used by legacy Python callers."""
import numpy as np
from mds.core.results import AtomIdentity, CoordinateResult
from mds.preprocessing.alignment import atom_identities


def coordinate_result(coords, *, frames=None, times=None, atoms=None):
    values = np.asarray(coords, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] != 3 or not values.shape[0] or not values.shape[1]:
        raise ValueError("Expected nonempty (frames, atoms, 3) coordinates")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite coordinates")
    count = len(values)
    frames = np.arange(count, dtype=np.int64) if frames is None else np.asarray(frames)
    times = np.arange(count, dtype=float) if times is None else np.asarray(times, dtype=float)
    if frames.shape != (count,) or times.shape != (count,) or not np.isfinite(times).all():
        raise ValueError("Frame and time arrays must match coordinates")
    identities = (tuple(AtomIdentity(i, "", i+1, "", "") for i in range(values.shape[1]))
                  if atoms is None else atom_identities(atoms))
    if len(identities) != values.shape[1]:
        raise ValueError("Atom count does not match coordinates")
    return CoordinateResult(values, frames, times, identities,
                            {"alignment": "external; caller guarantees pre-aligned coordinates", "frames": count})
