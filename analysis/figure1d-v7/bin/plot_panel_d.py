#!/usr/bin/env python3
"""Figure 1d v7: observed / expected chance hits against the E-value cut-off, three scores.

    plot_panel_d.py --results results/tables --out figure/

Main panel (89 x 62 mm, for the right of Figure 1, SVG viewBox x 600-1190, y 590-1000):
median over the 22 primary settings of R = chance hits / (queries x cut-off), matched regions,
with 95% fold-bootstrap bands. Supplement: every setting's curve per score, and matched against
operational regions.
"""
import argparse
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # fixed dates in SVG/PDF, so a rebuild writes the same bytes
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.patches import Patch  # noqa: E402

SCORES = {  # column -> (label, colour, marker); colours fixed by the figure spec
    "run": ("Raw run E-value", "#7044A5", "o"),
    "step": ("Step-adjusted run E-value", "#E69F00", "^"),
    "ka": ("Karlin–Altschul E-value", "#007961", "s"),
}
TICKS = [-3, -2, -1, 0, 1]
TICK_LABELS = ["0.001", "0.01", "0.1", "1", "10"]


def axes_common(ax, ymax):
    ax.axhline(1.0, color="black", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
    ax.set_xticks(TICKS, TICK_LABELS)
    ax.set_xlim(-3.15, 1.15)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("E-value cut-off")


def draw_main(ax, med, set_suffix="m", bands=True):
    for key, (label, colour, marker) in SCORES.items():
        d = med.filter(pl.col("score_col") == f"{key}_{set_suffix}").sort("cutoff_log10")
        x = d["cutoff_log10"].to_numpy()
        y = d["median_R"].to_numpy()
        sparse = d["sparse"].cast(pl.Boolean).to_numpy()
        if bands:
            ax.fill_between(x, d["lo95"].to_numpy(), d["hi95"].to_numpy(), color=colour, alpha=0.18,
                            linewidth=0, zorder=2)
        ax.plot(x, y, color=colour, linewidth=1.0, zorder=3)
        ax.plot(x[~sparse], y[~sparse], linestyle="none", marker=marker, markersize=3.2, color=colour, zorder=4)
        ax.plot(x[sparse], y[sparse], linestyle="none", marker=marker, markersize=3.2, markerfacecolor="white",
                markeredgecolor=colour, markeredgewidth=0.7, zorder=4)


def legend_handles(include_sparse=True):
    h = [Line2D([], [], color=c, marker=m, markersize=3.2, linewidth=1.0, label=l) for l, c, m in SCORES.values()]
    h.append(Line2D([], [], color="black", linestyle=(0, (3, 2)), linewidth=0.6, label="Observed = expected"))
    if include_sparse:
        h.append(Line2D([], [], color="0.3", marker="o", markersize=3.2, markerfacecolor="white", linestyle="none",
                        markeredgewidth=0.7, label="Fewer than 20 expected"))
        h.append(Patch(facecolor="0.3", alpha=0.18, linewidth=0, label="95% interval, SCOP folds resampled"))
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pf.use_style()
    plt.rcParams["savefig.dpi"] = 600
    med = pl.read_csv(a.results / "ratios_median.tsv", separator="\t").filter(pl.col("set") == "primary")
    n_set = int(med["n_settings"][0])
    ymax = max(2.0, float(np.ceil(med.filter(pl.col("score_col").is_in(["run_m", "step_m", "ka_m"]))["hi95"].max() * 2) / 2))

    # ---- main panel ----
    fig, ax = pf.figure(89, 62)
    draw_main(ax, med)
    axes_common(ax, ymax)
    ax.set_ylabel(f"Chance hits, observed / expected\n(median of {n_set} settings)")
    ax.legend(handles=legend_handles(), loc="upper left", frameon=False, borderaxespad=0.2,
              handlelength=1.8, labelspacing=0.3)
    with plt.rc_context({"savefig.bbox": None, "svg.hashsalt": "figure1d-v7"}):  # page at the size asked for; fixed ids
        pf.save(fig, str(a.out / "figure1d_calibration"), formats=("svg", "pdf", "png"))
    plt.close(fig)

    # ---- supplement: per-setting curves, matched regions ----
    bys = pl.read_csv(a.results / "ratios_by_setting.tsv", separator="\t").filter(pl.col("set") == "primary")
    ymax_s = max(2.0, float(np.ceil(bys.filter(pl.col("score_col").is_in(["run_m", "step_m", "ka_m"]))["R"].max())))
    fig, axs = pf.figure(183, 120, nrows=2, ncols=3)
    for j, (key, (label, colour, marker)) in enumerate(SCORES.items()):
        ax = axs[0, j]
        for s in bys["setting"].unique().sort():
            d = bys.filter((pl.col("setting") == s) & (pl.col("score_col") == f"{key}_m")).sort("cutoff_log10")
            ax.plot(d["cutoff_log10"], d["R"], color=pf.GREY, linewidth=0.5, alpha=0.8, zorder=2)
        d = med.filter(pl.col("score_col") == f"{key}_m").sort("cutoff_log10")
        ax.plot(d["cutoff_log10"], d["median_R"], color=colour, marker=marker, markersize=3, zorder=3)
        axes_common(ax, ymax_s)
        ax.set_ylabel("Observed / expected")
        ax.text(0.02, 0.98, f"{label}\ngrey: each of {n_set} settings", transform=ax.transAxes, va="top")
        pf.panel_label(ax, "abc"[j])
    # matched vs operational
    for j, (key, (label, colour, marker)) in enumerate(SCORES.items()):
        ax = axs[1, j]
        for suffix, style in (("m", "-"), ("o", (0, (1.5, 1.5)))):
            d = med.filter(pl.col("score_col") == f"{key}_{suffix}").sort("cutoff_log10")
            # No open markers here: in Figure 1d an open marker means "fewer than 20 expected".
            ax.plot(d["cutoff_log10"], d["median_R"], color=colour, linestyle=style,
                    marker=marker if suffix == "m" else None, markersize=3)
        axes_common(ax, ymax)
        ax.set_ylabel(f"Observed / expected (median)")
        ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top")
        if j == 0:  # one legend for d-f, in the first panel of the row
            ax.legend(handles=[Line2D([], [], color=pf.GREY, marker="o", markersize=3, label="solid, with markers: regions with all three scores"),
                               Line2D([], [], color=pf.GREY, linestyle=(0, (1.5, 1.5)), label="dotted, no markers: every region with this score")],
                      loc="upper left", bbox_to_anchor=(0.0, 0.9), frameon=False)
        pf.panel_label(ax, "def"[j])
    with plt.rc_context({"savefig.bbox": None, "svg.hashsalt": "figure1d-v7"}):  # page at the size asked for; fixed ids
        pf.save(fig, str(a.out / "figure1d_supplement_per_setting"), formats=("svg", "pdf", "png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
