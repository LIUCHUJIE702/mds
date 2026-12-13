"""Distance plots; importing analysis modules does not import matplotlib."""
from pathlib import Path
import numpy as np
from mds.core.results import DistanceResult, distance_distribution


def plot_distance(result: DistanceResult, output: Path, bins: int = 50):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    times, distances, stats = result.times_ps, result.distances_A, result.statistics
    region1, region2 = result.metadata["region1"], result.metadata["region2"]
    distribution = distance_distribution(result, bins)
    edges, probability = distribution.edges, distribution.probability
    label = f"{region1[0]}–{region1[1]} vs {region2[0]}–{region2[1]}"
    fig = Figure(figsize=(12, 4.5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    axes[0].plot(times / 1000, distances, linewidth=.7)
    axes[0].axhline(stats["mean_A"], color="tab:red", linestyle="--", label="Mean")
    axes[0].set(xlabel="Time (ns)", ylabel="COM distance (Å)")
    axes[0].legend()
    axes[1].stairs(probability / np.diff(edges), edges, fill=True, alpha=.7)
    axes[1].axvline(stats["mean_A"], color="tab:red", linestyle="--")
    axes[1].set(xlabel="COM distance (Å)", ylabel="Probability density (Å⁻¹)",
                title=f"Mean = {stats['mean_A']:.3f} Å; variance = {stats['variance_A2']:.3f} Å²")
    fig.suptitle(f"Mass-weighted region distance: {label}")
    fig.tight_layout()
    try:
        fig.savefig(output, dpi=180)
    finally:
        fig.clear()
