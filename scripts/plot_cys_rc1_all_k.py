#!/usr/bin/env python3
"""Show every requested k-size, with gaps for unfinished or unsummarized settings."""

import argparse
from pathlib import Path
import sys
import numpy as np
import polars as pl
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import pubfig as pf


def plot(data, settings, out):
    out.mkdir(parents=True, exist_ok=True)
    pf.use_style()
    fig, ax = pf.figure(pf.TWO_COLUMN_MM, 22)
    ax.set_axis_off()
    for x, label in [
        (0.16, "504 completed RC1 searches"),
        (0.5, "Count queries below E threshold"),
        (0.84, "All 168 alphabet and k settings"),
    ]:
        ax.text(
            x,
            0.5,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.6", facecolor="#F6F7F5", edgecolor="#5E6663"
            ),
        )
    for left, right in [(0.31, 0.35), (0.65, 0.69)]:
        ax.annotate(
            "",
            xy=(right, 0.5),
            xytext=(left, 0.5),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#2D7A8F"),
        )
    # Clear-figures: neutral boxes label input, operation and output; arrows show order.
    pf.save(fig, out / "workflow")
    plt.close(fig)
    alphabets = settings["alphabet"].unique(maintain_order=True).to_list()
    for metric, title in [
        ("n_toxin_hit", "toxin-labelled target"),
        ("n_other_hit", "target without toxin keyword"),
    ]:
        for page in range(2):
            chosen = alphabets[page * 5 : (page + 1) * 5]
            pf.use_style()
            fig, axes = pf.figure(pf.TWO_COLUMN_MM, 165, nrows=5, ncols=3, sharey=True)
            for row, alphabet in enumerate(chosen):
                ks = sorted(
                    settings.filter(pl.col("alphabet") == alphabet)["ksize"].to_list()
                )
                for col, clade in enumerate(("Arthropoda", "Cnidaria", "Mollusca")):
                    ax = axes[row, col]
                    for threshold, style in [(1.0, "-"), (10.0, "--")]:
                        baseline = data.filter(
                            (pl.col("alphabet") == "phmmer")
                            & (pl.col("clade") == clade)
                            & (pl.col("evalue") == threshold)
                        )
                        if baseline.height:
                            value = 100 * baseline[metric][0] / baseline["n_queries"][0]
                            ax.plot(
                                [ks[0], ks[-1]],
                                [value, value],
                                style,
                                color=pf.GREY,
                                label="phmmer E≤%s" % int(threshold),
                            )
                        sub = data.filter(
                            (pl.col("alphabet") == alphabet)
                            & (pl.col("clade") == clade)
                            & (pl.col("evalue") == threshold)
                        )
                        values = {
                            r["ksize"]: 100 * r[metric] / r["n_queries"]
                            for r in sub.to_dicts()
                        }
                        y = [values.get(k, np.nan) for k in ks]
                        ax.plot(
                            ks,
                            y,
                            style,
                            color=pf.OKABE_ITO["blue"],
                            marker=".",
                            label="kmerseek E≤%s" % int(threshold),
                        )
                    ax.set_ylim(-2, 102)
                    ax.set_yticks([0, 50, 100])
                    ax.set_xlim(ks[0] - 0.5, ks[-1] + 0.5)
                    ticks = sorted(
                        set(
                            [ks[0]]
                            + [
                                k
                                for k in ks
                                if k % 5 == 0 and k - ks[0] > 1 and ks[-1] - k > 1
                            ]
                            + [ks[-1]]
                        )
                    )
                    ax.set_xticks(ticks)
                    ax.set_title(alphabet + "\n" + clade)
                    if row == 4:
                        ax.set_xlabel("k-size (residues)")
                    if col == 0:
                        ax.set_ylabel("Queries with hit (%)")
            pf.shared_legend(fig, ncol=4, title="Queries with a " + title)
            # Clear-figures: x follows integer k, y is shared across all panels;
            # missing cells are NaN gaps; solid/dashed identify E thresholds;
            # blue/grey identify tools, with the same meaning on every panel.
            stem = out / ("swissprot_all_k_%s_%s" % (metric, page + 1))
            pf.save(fig, stem)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(pl.read_csv(args.summary), pl.read_csv(args.settings), args.out)
