#!/usr/bin/env python3
"""Plot toxin-labelled and other-target retrieval at two E-value thresholds."""

import argparse
import sys
from pathlib import Path
import polars as pl
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import pubfig as pf


def plot(source, out):
    data = pl.read_csv(source)
    alphabets = data["alphabet"].unique(maintain_order=True).to_list()
    pf.use_style()
    fig, axes = pf.figure(
        pf.TWO_COLUMN_MM, 145, nrows=2, ncols=3, sharex=True, sharey=True
    )
    for row, threshold in enumerate((1.0, 10.0)):
        for col, clade in enumerate(("Arthropoda", "Cnidaria", "Mollusca")):
            ax = axes[row, col]
            sub = data.filter(
                (pl.col("clade") == clade) & (pl.col("evalue") == threshold)
            )
            sub = pl.DataFrame({"alphabet": alphabets}).join(
                sub, on="alphabet", how="left"
            )
            assert sub.height == 11 and sub["n_queries"].null_count() == 0
            y = list(range(len(alphabets)))
            # One mark per target annotation class; a query may occur in both.
            ax.plot(
                100 * sub["n_other_hit"] / sub["n_queries"],
                [v + 0.12 for v in y],
                linestyle="none",
                marker="x",
                color=pf.GREY,
                label="Target without toxin keyword",
            )
            ax.plot(
                100 * sub["n_toxin_hit"] / sub["n_queries"],
                [v - 0.12 for v in y],
                linestyle="none",
                marker="o",
                color=pf.OKABE_ITO["blue"],
                label="Toxin-labelled target",
            )
            ax.set_xlim(-2, 102)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_yticks(y)
            ax.set_yticklabels(
                [
                    a + "  k" + str(int(k)) if a != "phmmer" else "phmmer"
                    for a, k in zip(sub["alphabet"], sub["ksize"])
                ]
            )
            ax.set_ylim(len(alphabets) - 0.5, -0.5)
            ax.set_title(
                "%s · %s queries\nE ≤ %s" % (clade, sub["n_queries"][0], int(threshold))
            )
            ax.grid(axis="y", color="#dddddd", linewidth=0.3)
            if row == 1:
                ax.set_xlabel("Queries with ≥1 hit (%)")
    pf.shared_legend(fig, ncol=2)
    # Clear-figures checks: common 0–100 axes, no missing cells, fixed alphabet order,
    # labels name each k, legend precedes marks, both E=1 and E=10 shown.
    pf.save(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plot(a.source, a.out)
