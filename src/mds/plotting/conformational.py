"""Render calculated observables with independent Agg canvases."""
import numpy as np


def _figure(size):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    return fig, fig.subplots()


def _save(fig, path):
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    finally:
        fig.clear()


def plot_rmsf(result, output):
    fig, ax = _figure((9, 4))
    ax.plot(np.arange(1, len(result.values_A) + 1), result.values_A, linewidth=.8)
    ax.set(xlabel="Atom index (see CSV for residue mapping)", ylabel="RMSF (Å)", title="Aligned atom RMSF")
    _save(fig, output)


def plot_pca(projection, output):
    if projection.scores.shape[1] < 2:
        raise ValueError("PCA plot requires at least two components")
    fig, ax = _figure((6, 5))
    points = ax.scatter(*projection.scores[:, :2].T, c=projection.times_ps / 1000, s=5, alpha=.65)
    fig.colorbar(points, ax=ax, label="Time (ns)")
    ax.set(xlabel="PC1 (Å)", ylabel="PC2 (Å)", title="Aligned coordinate PCA")
    _save(fig, output)


def plot_fel(result, output):
    fig, ax = _figure((6, 5))
    maximum = float(np.nanmax(result.free_energy_kJ_mol))
    mesh = ax.pcolormesh(result.xedges, result.yedges, np.ma.masked_invalid(result.free_energy_kJ_mol.T),
                         shading="auto", cmap="viridis", vmin=0, vmax=maximum if maximum > 0 else 1.)
    fig.colorbar(mesh, ax=ax, label="Relative free energy (kJ/mol)")
    ax.set(xlabel=result.metadata.get("x_label", "CV1"), ylabel=result.metadata.get("y_label", "CV2"),
           title=f"Free energy landscape ({result.metadata['temperature_K']:g} K)")
    _save(fig, output)
