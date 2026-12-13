from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save batch figures without opening windows.
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd

DISTANCE_ROOT = Path(__file__).resolve().parent / "analysis_results" / "distance"
OUTPUT_ROOT = Path(__file__).resolve().parent / "graph"
BIN_WIDTH = 0.1  # Angstrom; shared by all conditions and residue pairs.
START_NS = 10.0
END_NS = 30.0
FIGURE_WIDTH_MM = 89  # Nature single-column width; use 183 for double-column.
FIGURE_HEIGHT_MM = 70
EXPORT_DPI = 600
USE_REGION_MAPPING = True  # False: show original residue ranges in titles.
REGION_MAPPING = {
    "2375-2387": "a",
    "2418-2436": "b",
    "2448-2461": "c",
    "2575-2592": "d",
    "2597-2611": "e",
    "2325-2339": "x1",
    "2347-2357": "x2",
    "2496-2510": "x3",

}


def plot_histogram(distance, title, bin_edges, y_max, x_limits, output_path):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.18, top=0.74)
    fig.suptitle(title, fontsize=7, y=0.97)
    # Omit empty bins outside this dataset; retained edges stay globally aligned.
    start = max(0, np.searchsorted(bin_edges, distance.min(), side="right") - 1)
    stop = min(len(bin_edges), np.searchsorted(bin_edges, distance.max(), side="right") + 1)
    visible_edges = bin_edges[start:stop]
    ax.hist(distance, bins=visible_edges, density=False, color="#F3D1BC",
            edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Distance (Å)", fontsize=7, labelpad=4)
    ax.set_ylabel("Count", fontsize=7, labelpad=4)
    # Reserve a separate header area so statistics never obscure the bars.
    fig.text(0.97, 0.88,
            f"Mean = {distance.mean():.2f} Å\nSD = {distance.std(ddof=1):.2f} Å",
            ha="right", va="top", fontsize=6.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(axis="both", direction="out", length=3, width=0.6, pad=3, labelsize=6.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%d"))
    # All conditions and repeats of the same helix pair share this range.
    ax.set_xlim(*x_limits)
    ax.set_ylim(0, y_max)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid tight cropping: preserve the exact physical page dimensions.
    fig.savefig(output_path.with_suffix(".png"), dpi=EXPORT_DPI, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(output_path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main():
    csv_paths = sorted(DISTANCE_ROOT.rglob("distance_by_frame.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No distance_by_frame.csv found in {DISTANCE_ROOT}")

    datasets = []
    for csv_path in csv_paths:
        data = pd.read_csv(csv_path, usecols=["frame", "time_ps", "distance_A"])
        # Include both endpoints; select by recorded time rather than row number.
        window = data.loc[data["time_ps"].between(START_NS * 1000, END_NS * 1000)]
        if window.empty:
            raise ValueError(f"No data in {START_NS}-{END_NS} ns: {csv_path}")
        distance = window["distance_A"].to_numpy(dtype=float)
        print(f"{csv_path.parent.name}: {len(window)} frames, "
              f"frame {window['frame'].min()}-{window['frame'].max()}, "
              f"{window['time_ps'].min() / 1000:g}-{window['time_ps'].max() / 1000:g} ns")
        finite = np.isfinite(distance)
        if not finite.all():
            print(f"WARNING: Dropping {(~finite).sum()} non-finite values from {csv_path}")
        distance = distance[finite]
        if distance.size < 2:
            raise ValueError(f"At least two finite distances required: {csv_path}")
        datasets.append((csv_path, distance))

    # Integer multiples of the width ensure identical edges across all figures.
    first_bin = int(np.floor(min(x.min() for _, x in datasets) / BIN_WIDTH))
    last_bin = int(np.ceil(max(x.max() for _, x in datasets) / BIN_WIDTH))
    bin_edges = np.arange(first_bin, last_bin + 1) * BIN_WIDTH
    if bin_edges.size < 2:
        bin_edges = np.array([first_bin, first_bin + 1]) * BIN_WIDTH
    counts = [np.histogram(x, bins=bin_edges)[0] for _, x in datasets]
    for (_, distance), count in zip(datasets, counts):
        assert count.sum() == distance.size, "Bins must include every frame."
    y_max = max(int(count.max()) for count in counts) * 1.12
    pair_ranges = {}
    for csv_path, distance in datasets:
        pair = csv_path.relative_to(DISTANCE_ROOT).parts[0]
        low, high = pair_ranges.get(pair, (np.inf, -np.inf))
        pair_ranges[pair] = (min(low, distance.min()), max(high, distance.max()))
    pair_limits = {}
    for pair, (low, high) in pair_ranges.items():
        padding = max((high - low) * 0.12, BIN_WIDTH)
        pair_limits[pair] = (low - padding, high + padding)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    for csv_path, distance in datasets:
        relative_path = csv_path.relative_to(DISTANCE_ROOT)
        title = " | ".join(relative_path.parts[:3]).replace("＆", "&")
        if USE_REGION_MAPPING:
            for region, label in REGION_MAPPING.items():
                title = title.replace(region, label)
        title += f" | {START_NS:g}-{END_NS:g} ns"
        filename = "__".join(relative_path.parts[:-1]) + "__histogram.png"
        output_path = OUTPUT_ROOT / filename
        plot_histogram(distance, title, bin_edges, y_max,
                       pair_limits[relative_path.parts[0]], output_path)

    print(f"Saved {len(datasets)} histograms to {OUTPUT_ROOT}")
    print(f"Shared bins: {len(bin_edges) - 1}, width: {BIN_WIDTH} A, "
          f"range: {bin_edges[0]:.2f}-{bin_edges[-1]:.2f} A; Count axis: 0-{y_max:.2f}")


if __name__ == "__main__":
    main()
