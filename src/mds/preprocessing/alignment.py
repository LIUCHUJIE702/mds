"""Collect aligned coordinates once for RMSF and PCA without modifying frames."""
from dataclasses import asdict
import numpy as np
import MDAnalysis as mda
from mds.config import CoordinateConfig
from mds.core.results import AtomIdentity, CoordinateResult
from mds.core.trajectory import AnalysisContext
from mds.preprocessing.pbc import WholeProtein


def atom_identities(atoms):
    return tuple(AtomIdentity(int(a.index), str(a.segid), int(a.resid), str(a.resname), str(a.name))
                 for a in atoms)


def collect_aligned_coordinates(context: AnalysisContext, config: CoordinateConfig, *, reference_metadata=None) -> CoordinateResult:
    protein = context.universe.select_atoms("protein")
    if config.segid is not None:
        protein = protein[protein.segids == config.segid]
    if not len(protein):
        raise ValueError("No protein atoms selected")
    if len(protein.segments) != 1:
        raise ValueError("Multiple protein segments: specify --segid")
    atoms = protein.select_atoms(config.selection)
    fit = protein.select_atoms(config.fit_selection)
    if not len(atoms) or len(fit) < 3:
        raise ValueError("Analysis selection must be nonempty; fitting requires at least 3 atoms")
    frames = np.asarray(context.frames.indices(len(context.universe.trajectory)), dtype=np.int64)
    required = len(frames) * len(atoms) * 3 * 8
    if required > config.max_coordinate_mb * 1024 ** 2:
        raise ValueError(f"Aligned coordinates need {required / 1024**2:.1f} MiB; increase --step or --max-coordinate-mb")
    coordinates = np.empty((len(frames), len(atoms), 3), dtype=np.float64)
    times = np.empty(len(frames), dtype=np.float64)
    transforms = (WholeProtein(protein),) if config.make_whole else ()
    reference = None
    if reference_metadata is not None:
        expected = dict(selection=config.selection, fit_selection=config.fit_selection,
                        make_whole=config.make_whole, fit_atoms=[asdict(a) for a in atom_identities(fit)])
        for key, value in expected.items():
            if reference_metadata.get(key) != value:
                raise ValueError(f"Reference preprocessing differs: {key}")
        reference = np.asarray(reference_metadata["reference_fit_A"], dtype=np.float64)
        if reference.shape != (len(fit), 3) or not np.isfinite(reference).all() or np.linalg.matrix_rank(reference) < 2:
            raise ValueError("Invalid alignment reference")
    for i, (_, ts) in enumerate(context.iter_frames(transforms)):
        mobile = fit.positions.astype(np.float64)
        target = atoms.positions.astype(np.float64)
        if not np.isfinite(mobile).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite coordinates")
        center = mobile.mean(axis=0)
        mobile -= center
        if np.linalg.matrix_rank(mobile) < 2:
            raise ValueError("Fitting atoms are collinear; rotation is ambiguous")
        if reference is None:
            reference = mobile.copy()
        # Row-vector Kabsch fit with reflection explicitly excluded.
        u, _, vt = np.linalg.svd(mobile.T @ reference)
        correction = np.eye(3)
        correction[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ correction @ vt
        coordinates[i] = (target - center) @ rotation
        times[i] = ts.time
    metadata = dict(source=dict(context.source), selection=config.selection,
                    fit_selection=config.fit_selection, segid=str(protein.segments[0].segid),
                    make_whole=config.make_whole, alignment="unweighted Kabsch; first selected frame, centered",
                    reference_frame=int(frames[0]) if reference_metadata is None else reference_metadata["reference_frame"],
                    reference_fit_A=reference.tolist(),
                    fit_atoms=[asdict(a) for a in atom_identities(fit)],
                    frames=len(frames), start=context.frames.start, stop=context.frames.stop,
                    step=context.frames.step, units={"coordinates": "angstrom", "time": "ps"},
                    numpy_version=np.__version__, mdanalysis_version=mda.__version__)
    return CoordinateResult(coordinates, frames, times, atom_identities(atoms), metadata)
