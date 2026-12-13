"""PCA fitting and reusable projection on aligned coordinates."""
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from mds.core.results import CoordinateResult, PCAModel, ProjectionResult


def _matrix(data):
    coords = np.asarray(data.coordinates_A, dtype=np.float64)
    if coords.ndim != 3 or coords.shape != (len(data.frames), len(data.atoms), 3) or not len(coords):
        raise ValueError("Expected nonempty (frames, atoms, 3) coordinates and matching frame IDs")
    if not np.isfinite(coords).all():
        raise ValueError("Non-finite coordinates")
    return coords.reshape(len(coords), -1)


def fit_pca(data: CoordinateResult, n_components: int = 2) -> PCAModel:
    matrix = _matrix(data)
    if len(matrix) < 2 or not 1 <= n_components <= min(matrix.shape):
        raise ValueError("PCA requires at least 2 frames and n_components <= min(frames, features)")
    if np.sum(np.var(matrix, axis=0)) <= np.finfo(float).eps:
        raise ValueError("PCA requires nonzero coordinate variance")
    estimator = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
    estimator.fit(matrix)
    return PCAModel(estimator.mean_, estimator.components_, estimator.explained_variance_,
                    estimator.explained_variance_ratio_, data.atoms,
                    dict(data.metadata, solver="randomized", random_state=0,
                         sklearn_version=sklearn.__version__, n_components=n_components))


def project_pca(data: CoordinateResult, model: PCAModel) -> ProjectionResult:
    matrix = _matrix(data)
    if data.atoms != model.atoms:
        raise ValueError("PCA atom identities/order differ from the fitted model")
    for key in ("selection", "fit_selection", "make_whole", "alignment", "fit_atoms", "reference_fit_A"):
        if data.metadata.get(key) != model.metadata.get(key):
            raise ValueError(f"PCA preprocessing differs from model: {key}; align to the same reference")
    scores = (matrix - model.mean) @ model.components.T
    return ProjectionResult(scores, data.frames.copy(), data.times_ps.copy(),
                            dict(data.metadata, model_source=model.metadata.get("source", {})))
