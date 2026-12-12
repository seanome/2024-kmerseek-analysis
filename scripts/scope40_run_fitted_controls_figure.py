#!/usr/bin/env python3
"""Why the run E-value returns fewer chance hits than its value says (kmerseek PR 173).

Input: tables/scope40_run_fitted_controls/*.counts.tsv, written by
nextflow-runs/scope40-hitlists/pilot_run_fitted/controls.sbatch. Each is one search of the
15,177 SCOPe40 domains, each shuffled keeping its dipeptide counts, against the real
domains, so every hit is chance. `pairs`, `run` rows: query-target pairs whose smallest
region_run_evalue is at or below the cut-off, per query.

Two things lower that count below the cut-off even when runs occur exactly as often as
chance predicts:
  step   a run length is a whole number, so runs passing a cut-off c have E-values from
         c x Pr(same) to c: on average c x (1 - Pr(same)) / ln(1 / Pr(same)) pass.
  ends   the formula counts every pair of positions as a possible run start; a run of L
         positions cannot start in the last L - 1 positions of either domain. `FIT_SHARE`
         is the share of start pairs that leave room, from the 15,177 domain lengths
         (mean 184.8 residues), at the run length that has E-value 1.

Writes figures/scope40_run_fitted_controls_kmerseek_pr173.{svg,png} and
tables/scope40_run_fitted_controls.tsv.
"""
import math
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

COUNTS = REPO / "tables" / "scope40_run_fitted_controls"
TABLE = REPO / "tables" / "scope40_run_fitted_controls.tsv"
FIGURE = REPO / "figures" / "scope40_run_fitted_controls_kmerseek_pr173"
# search: (panel title, database Pr(same), run length at E-value 1, share of starts that fit)
SEARCHES = {
    "protein20.k4.c_max": ("protein20, k=4", 0.062, 7, 0.926),
    "hp_thomas_dill2.k16.c2": ("hp_thomas_dill2, k=16", 0.511, 29, 0.711),
}
SOURCES = {
    "": ("Pr(same) from the run's own residues (default)", pf.OKABE_ITO["vermillion"], "o"),
    ".pr_same_protein": ("Pr(same) from the two whole proteins", pf.OKABE_ITO["blue"], "s"),
}


def step_mean(pr_same: float) -> float:
    return (1 - pr_same) / math.log(1 / pr_same)


def load() -> pl.DataFrame:
    frames = []
    for search, (_, pr_same, _, fit_share) in SEARCHES.items():
        for suffix, (label, _, _) in SOURCES.items():
            path = COUNTS / f"{search}.shuffled.exact.null_database{suffix}.counts.tsv"
            frames.append(
                pl.read_csv(path, separator="\t")
                .filter((pl.col("counted") == "pairs") & (pl.col("column") == "run"))
                .select(
                    pl.lit(search).alias("search"),
                    pl.lit(label).alias("pr_same_from"),
                    "cutoff",
                    pl.col("n").alias("n_pairs"),
                    pl.col("per_query").alias("pairs_per_query"),
                    (pl.col("per_query") / pl.col("cutoff")).alias("ratio"),
                    pl.lit(step_mean(pr_same)).alias("step_mean"),
                    pl.lit(step_mean(pr_same) * fit_share).alias("step_and_ends"),
                )
            )
    return pl.concat(frames)


def main() -> None:
    table = load()
    table.write_csv(TABLE, separator="\t", float_precision=4)
    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 62, ncols=2, sharey=True)
    for ax, (search, (title, pr_same, _, fit_share)) in zip(axs, SEARCHES.items()):
        ax.axhline(1, color="black", lw=0.8, label="1: as many chance hits as the E-value says")
        ax.axhline(step_mean(pr_same), color=pf.GREY, lw=1, ls="--",
                   label="expected: run lengths are whole numbers")
        ax.axhline(step_mean(pr_same) * fit_share, color=pf.OKABE_ITO["bluish_green"], lw=1, ls=":",
                   label="expected: whole numbers, and runs must fit inside the domain")
        for label, colour, marker in SOURCES.values():
            rows = table.filter((pl.col("search") == search) & (pl.col("pr_same_from") == label))
            ax.plot(rows["cutoff"], rows["ratio"], color=colour, marker=marker, lw=1, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
        ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1], ["0.05", "0.1", "0.2", "0.5", "1"])
        ax.minorticks_off()
        ax.set_ylim(0.04, 1.4)
        ax.set_xlabel("Run E-value cut-off")
        ax.text(0.03, 0.04, f"kmerseek {title}\nshuffled queries: every hit is chance",
                transform=ax.transAxes, va="bottom")
    axs[0].set_ylabel("Chance hits per query ÷ cut-off")
    pf.shared_legend(fig, ncol=1)
    for ax, letter in zip(axs, "ab"):
        pf.panel_label(ax, letter)
    pf.save(fig, str(FIGURE))


if __name__ == "__main__":
    main()
