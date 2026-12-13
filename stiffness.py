"""Effective distance stiffness from independent MD runs (mean +/- run SD).

The harmonic equilibrium approximation gives k_eff = k_B*T/Var(distance).
For multimodal/nonstationary trajectories this is a global fluctuation metric,
not a local potential curvature. Frames are not independent replicates.
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

# Share the time window, mapping switch, and physical dimensions with plot.py.
from plot import (
    DISTANCE_ROOT, OUTPUT_ROOT, START_NS, END_NS, USE_REGION_MAPPING,
    REGION_MAPPING, FIGURE_WIDTH_MM, FIGURE_HEIGHT_MM, EXPORT_DPI,
)

BOLTZMANN_J_PER_K = 1.380649e-23  # Exact SI value; R/N_A.
ANGSTROM_TO_M = 1e-10
COMPARISON_SYSTEM = "WT"
TEMPERATURES_K = (300, 318)
EXPECTED_REPLICATES = 3
COLORS = ("#BDD6E6", "#F3D1BC")


def effective_stiffness(temperature_k, sd_angstrom):
    """Return N/m = J/m²; use each run's temporal sample SD, not its SEM."""
    if temperature_k <= 0 or not np.isfinite(sd_angstrom) or sd_angstrom <= 0:
        raise ValueError("Positive temperature and finite, positive distance SD required.")
    return BOLTZMANN_J_PER_K * temperature_k / (sd_angstrom * ANGSTROM_TO_M) ** 2


def pair_label(pair):
    label = pair.replace("＆", "&")
    if USE_REGION_MAPPING:
        for region, alias in REGION_MAPPING.items():
            label = label.replace(region, alias)
    return label


def collect_runs():
    rows = []
    for path in sorted(DISTANCE_ROOT.rglob("distance_by_frame.csv")):
        relative = path.relative_to(DISTANCE_ROOT)
        pair, system, temperature = relative.parts[:3]
        match = re.fullmatch(r"(\d+(?:\.\d+)?)K", temperature)
        if match is None:
            raise ValueError(f"Cannot parse temperature folder: {temperature}")
        temperature_k = float(match[1])
        data = pd.read_csv(path, usecols=["frame", "time_ps", "distance_A"])
        selected = data.loc[data.time_ps.between(START_NS * 1000, END_NS * 1000)]
        distances = selected.distance_A.to_numpy(dtype=float)
        if len(distances) < 2 or not np.isfinite(distances).all():
            raise ValueError(f"Window needs at least two finite distances: {path}")
        sd = distances.std(ddof=1)
        rows.append(dict(
            pair=pair, pair_label=pair_label(pair), system=system,
            temperature_K=temperature_k, run=path.parent.name,
            source_csv=str(relative), start_ns=START_NS, end_ns=END_NS,
            original_frames=len(data), selected_frames=len(selected),
            first_frame=int(selected.frame.min()), last_frame=int(selected.frame.max()),
            first_time_ns=selected.time_ps.min() / 1000,
            last_time_ns=selected.time_ps.max() / 1000,
            mean_distance_A=distances.mean(), sd_distance_A=sd,
            stiffness_N_per_m=effective_stiffness(temperature_k, sd),
        ))
    if not rows:
        raise FileNotFoundError(f"No distance data in {DISTANCE_ROOT}")
    return pd.DataFrame(rows)


def summarize(runs):
    # Transform each run first; averaging SDs before the inverse square is wrong.
    summary = runs.groupby(["pair", "pair_label", "system", "temperature_K"], as_index=False).agg(
        n_runs=("stiffness_N_per_m", "size"),
        mean_stiffness_N_per_m=("stiffness_N_per_m", "mean"),
        sd_stiffness_N_per_m=("stiffness_N_per_m", "std"),
    )
    if not summary.n_runs.eq(EXPECTED_REPLICATES).all():
        raise ValueError("Each pair/system/temperature must have exactly three independent runs. "
                         "Check for duplicate batches or missing runs.")
    return summary


def temperature_comparison(summary):
    records = []
    system_data = summary.loc[summary.system.eq(COMPARISON_SYSTEM)]
    for pair, group in system_data.groupby("pair", sort=True):
        indexed = group.set_index("temperature_K")
        if not set(TEMPERATURES_K).issubset(indexed.index):
            raise ValueError(f"Missing low/high temperature for {pair}, {COMPARISON_SYSTEM}")
        low, high = (indexed.loc[t] for t in TEMPERATURES_K)
        delta = high.mean_stiffness_N_per_m - low.mean_stiffness_N_per_m
        records.append(dict(
            pair=pair, pair_label=pair_label(pair), system=COMPARISON_SYSTEM,
            low_temperature_K=TEMPERATURES_K[0], high_temperature_K=TEMPERATURES_K[1],
            low_mean_N_per_m=low.mean_stiffness_N_per_m,
            low_sd_N_per_m=low.sd_stiffness_N_per_m,
            high_mean_N_per_m=high.mean_stiffness_N_per_m,
            high_sd_N_per_m=high.sd_stiffness_N_per_m,
            delta_mean_N_per_m=delta,
            percent_change=100 * delta / low.mean_stiffness_N_per_m,
        ))
    if not records:
        raise ValueError(f"No temperature comparisons for {COMPARISON_SYSTEM}")
    return pd.DataFrame(records)


def draw_comparison(runs, summary, changes, prefix):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.22, top=0.78)
    fig.suptitle(f"{COMPARISON_SYSTEM} | {START_NS:g}-{END_NS:g} ns", fontsize=7, y=0.98)
    pairs = changes.pair.tolist()
    x = np.arange(len(pairs))
    width = 0.32
    upper_extents = []
    for index, temperature in enumerate(TEMPERATURES_K):
        group = summary.loc[(summary.system == COMPARISON_SYSTEM) &
                            (summary.temperature_K == temperature)].set_index("pair").loc[pairs]
        mean = group.mean_stiffness_N_per_m.to_numpy()
        sd = group.sd_stiffness_N_per_m.to_numpy()
        centers = x + (index - 0.5) * width
        ax.bar(centers, mean, width=width, color=COLORS[index],
               yerr=sd, capsize=2, error_kw={"elinewidth": 0.6, "capthick": 0.6},
               label=f"{temperature:g} K")
        upper_extents.extend(mean + sd)
        for pair, center in zip(pairs, centers):
            values = runs.loc[(runs.pair == pair) & (runs.system == COMPARISON_SYSTEM) &
                              (runs.temperature_K == temperature), "stiffness_N_per_m"].to_numpy()
            ax.scatter(center + np.linspace(-0.07, 0.07, len(values)), values,
                       s=8, color="#333333", linewidths=0, zorder=4)
            upper_extents.extend(values)
    ax.set_xticks(x, [pair_label(p) for p in pairs])
    ax.set_xlabel("Helix pair", fontsize=7, labelpad=4)
    ax.set_ylabel("Effective stiffness (N/m)", fontsize=7, labelpad=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylim(0, max(upper_extents) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(direction="out", length=3, width=0.6, labelsize=6.5, pad=3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=2,
              frameon=False, fontsize=6.5, borderaxespad=0)
    fig.text(0.5, 0.035, "Mean ± SD; n = 3 independent simulations", ha="center", fontsize=6.5)
    fig.savefig(prefix.with_suffix(".png"), dpi=EXPORT_DPI, facecolor="white")
    fig.savefig(prefix.with_suffix(".pdf"), facecolor="white")
    fig.savefig(prefix.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    runs = collect_runs()
    summary = summarize(runs)
    changes = temperature_comparison(summary)
    runs.to_csv(OUTPUT_ROOT / "stiffness_per_run.csv", index=False)
    summary.to_csv(OUTPUT_ROOT / "stiffness_summary.csv", index=False)
    changes.to_csv(OUTPUT_ROOT / "stiffness_temperature_changes.csv", index=False)
    prefix = OUTPUT_ROOT / f"stiffness_{COMPARISON_SYSTEM}_{START_NS:g}-{END_NS:g}ns"
    draw_comparison(runs, summary, changes, prefix)
    methods = (
        "Effective distance stiffness: k_eff = R*T/(N_A*SD_distance^2) = k_B*T/SD_distance^2.\n"
        "k_B = 1.380649e-23 J/K (exact); SD in angstrom is converted to meters; output N/m.\n"
        f"Window: {START_NS:g}-{END_NS:g} ns, inclusive, selected by time_ps.\n"
        "Each run uses temporal sample SD (ddof=1); transform each run separately, then average k.\n"
        "Bars: arithmetic mean k; error bars: sample SD of three independent run-level k values.\n"
        "Dots: independent simulations, not trajectory frames. No significance tests performed.\n"
        "Temperature changes are differences and percent changes of group means, not paired-run effects.\n"
        "RL data are tabulated; only WT has both temperatures and is plotted by default.\n"
        "Interpretation requires equilibrium/stationarity and an approximately harmonic 1D distance coordinate.\n"
        "Multimodality or drift makes this a global fluctuation-derived effective stiffness, not local curvature.\n"
        "No stationarity, convergence or harmonicity certification is implied. No frames are pooled across runs.\n"
        "References: https://jpigles.github.io/md-course/05-force-field-form.html ; "
        "https://physics.nist.gov/cuu/Constants/Value/k.html\n"
    )
    (OUTPUT_ROOT / "stiffness_methods.txt").write_text(methods, encoding="utf-8")
    print(f"Calculated {len(runs)} runs; saved figure and source tables in {OUTPUT_ROOT}")
    print(changes[["pair_label", "low_mean_N_per_m", "high_mean_N_per_m", "percent_change"]].to_string(index=False))


if __name__ == "__main__":
    main()
