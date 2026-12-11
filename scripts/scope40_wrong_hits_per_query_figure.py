#!/usr/bin/env python3
"""The spread behind "different-fold hits per query": how many queries have 0, 1, 2, ...

Input: tables/scope40_run_fitted_controls/<search>.real.extended.null_database
.pr_same_<setting>.wrong_hits_per_query.tsv, from
nextflow-runs/scope40-hitlists/bin/scope40_wrong_hits_per_query.py: for each run E-value
(formula, mid-p, fitted, fitted mid-p), the number of the 5,713 benchmark queries with each
count of different-fold hits at or below an E-value of 1.

Drawn for the formula at mid-p (`region_run_evalue_midp`). The reference line is what an
E-value that keeps its promise gives: one chance hit per query on average, falling on
queries independently, so the number of queries with n hits is 5,713 x e^-1 / n!.

Writes figures/scope40_wrong_hits_per_query_kmerseek_pr173.{svg,png} and
tables/scope40_wrong_hits_per_query.tsv.
"""
import math
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

CONTROLS = REPO / "tables" / "scope40_run_fitted_controls"
TABLE = REPO / "tables" / "scope40_wrong_hits_per_query.tsv"
FIGURE = REPO / "figures" / "scope40_wrong_hits_per_query_kmerseek_pr173"
SEARCHES = {
    "protein20.k4.c_max": "protein20, k=4",
    "hsdm17.k4.c_max": "hsdm17, k=4",
    "hp_thomas_dill2.k16.c2": "hp_thomas_dill2, k=16",
}
# --pr-same-from value: (legend name, colour, marker)
SETTINGS = {
    "region-scaled": ("run's own residues × the proteins' overlap", pf.OKABE_ITO["blue"], "o"),
    "region-database": (
        "run's own residues, database composition as background",
        pf.OKABE_ITO["vermillion"],
        "D",
    ),
}
SCORE = "midp"
MAX_HITS = 8


def load() -> pl.DataFrame:
    frames = []
    for search in SEARCHES:
        for setting in SETTINGS:
            stem = f"{search}.real.extended.null_database.pr_same_{setting}"
            path = CONTROLS / f"{stem}.wrong_hits_per_query.tsv"
            if path.exists():
                frames.append(
                    pl.read_csv(path, separator="\t").select(
                        pl.lit(search).alias("search"), pl.lit(setting).alias("pr_same_from"), pl.all()
                    )
                )
    return pl.concat(frames)


def draw_panel(ax, rows: pl.DataFrame, title: str) -> None:
    n_queries = rows["n_benchmark_queries"][0]
    xs = list(range(MAX_HITS + 1))
    promised = [n_queries * math.exp(-1) / math.factorial(n) for n in xs]
    ax.plot(xs, promised, color="black", lw=1, marker="_", ms=5,
            label="an E-value of 1 that keeps its promise: 1 chance hit per query on average")
    for setting, (name, colour, marker) in SETTINGS.items():
        part = rows.filter(pl.col("pr_same_from") == setting).sort("n_wrong_hits")
        if part.height == 0:
            continue
        mean = (part["n_wrong_hits"] * part["n_queries_with_that_many"]).sum() / n_queries
        ax.plot(part["n_wrong_hits"], part["n_queries_with_that_many"], ls="", marker=marker,
                ms=3.5, color=colour, label=f"Pr(same) from the {name}")
        ax.text(0.97, 0.80 - 0.09 * list(SETTINGS).index(setting), f"mean {mean:.2f} per query",
                transform=ax.transAxes, ha="right", color=colour, fontsize=6)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(-0.3, 6000)
    ax.set_yticks([0, 1, 10, 100, 1000, 5000], ["0", "1", "10", "100", "1,000", "5,000"])
    ax.minorticks_off()
    ax.set_xticks(xs)
    ax.set_xlabel("Different-fold hits of one query\nat a mid-p run E-value of 1 or below")
    ax.text(0.97, 0.97, f"kmerseek {title}", transform=ax.transAxes, va="top", ha="right")


def main() -> None:
    table = load()
    table.write_csv(TABLE, separator="\t")
    rows = table.filter(pl.col("score") == SCORE)
    searches = [s for s in SEARCHES if s in rows["search"].unique().to_list()]
    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 62, ncols=len(searches), sharey=True)
    for ax, search in zip(axs, searches):
        draw_panel(ax, rows.filter(pl.col("search") == search), SEARCHES[search])
    axs[0].set_ylabel("Queries (of 5,713)")
    pf.shared_legend(fig, ncol=1)
    for ax, letter in zip(axs, "abc"):
        pf.panel_label(ax, letter)
    pf.save(fig, str(FIGURE))


if __name__ == "__main__":
    main()
