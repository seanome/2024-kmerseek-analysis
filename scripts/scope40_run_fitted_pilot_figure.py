#!/usr/bin/env python3
"""SCOPe40 pilot of kmerseek PR 173: the run E-value with K_run and r_run fitted on the index.

Input: the <search>.<column>.evalue_check.tsv files of
nextflow-runs/scope40-hitlists/pilot_run_fitted/search.sbatch, copied to a local folder.
<column> is `run` (region_run_evalue, the formula alone) or `fitted`
(region_run_fitted_evalue); a search name ending in `.open` was made with every search
filter open.

  scope40_run_fitted_pilot_figure.py --collect DIR

writes
  tables/scope40_run_fitted_pilot.tsv   search, filters, column, cutoff, n_fp, fp_per_query,
                                        ratio (fp_per_query / cutoff), pr_same, step_mean
  figures/scope40_run_fitted_pilot_kmerseek_pr173.{svg,png}

Decision rule, set before the run: every search returns 0.5 to 2 different-fold hits per
query at a fitted run E-value of 1.

A run length is a whole number, and one more agreeing position multiplies the run E-value
by Pr(same). The runs passing a cut-off c therefore have E-values from c x Pr(same) to c,
and a calibrated E-value gives between Pr(same) and 1 times c hits per query. Averaged
over where in that step the cut-off falls (evenly, on the ln scale), it gives
c x (1 - Pr(same)) / ln(1 / Pr(same)): `step_mean`.
"""
import argparse
import math
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TABLE = REPO / "tables" / "scope40_run_fitted_pilot.tsv"
FIGURE = REPO / "figures" / "scope40_run_fitted_pilot_kmerseek_pr173"
RULE = (0.5, 2.0)
# The database's match probability, Pr(same), as each pilot index's index.log prints it
# ("Closed form at the database's own match probability ...").
PR_SAME = {"hp_thomas_dill2.k16.c2": 0.510, "hsdm17.k4.c_max": 0.101, "protein20.k4.c_max": 0.060}
CUTOFFS = (0.01, 100.0)
# Fewest different-fold hits a point is drawn for; below it the count is mostly noise.
MIN_FP = 10
COLOUR = {"run": pf.OKABE_ITO["vermillion"], "fitted": pf.OKABE_ITO["blue"]}
MARKER = {"run": "s", "fitted": "o"}
BAND = "#dddddd"


def step_mean(pr_same):
    """Hits per query at a cut-off of 1 for a calibrated whole-number score."""
    return (1 - pr_same) / math.log(1 / pr_same)


def collect(folder):
    rows = []
    for path in sorted(folder.glob("*.evalue_check.tsv")):
        stem = path.name[: -len(".evalue_check.tsv")]
        if stem.startswith("kmerseek."):  # tables of an earlier analysis in the same folder
            continue
        search, column = stem.rsplit(".", 1)
        filters = "open" if search.endswith(".open") else "as in the 0.5.0 run"
        search = search.removesuffix(".open")
        table = pl.read_csv(path, separator="\t").filter(
            pl.col("reported_evalue").is_between(*CUTOFFS))
        rows.append(table.select(
            pl.lit(search).alias("search"), pl.lit(filters).alias("filters"),
            pl.lit(column).alias("column"), pl.col("reported_evalue").alias("cutoff"), "n_fp",
            pl.col("measured_fp_per_query").alias("fp_per_query"),
            (pl.col("measured_fp_per_query") / pl.col("reported_evalue")).alias("ratio"),
            pl.lit(PR_SAME[search]).alias("pr_same"),
            pl.lit(step_mean(PR_SAME[search])).alias("step_mean")))
    out = pl.concat(rows)
    TABLE.parent.mkdir(exist_ok=True)
    out.write_csv(TABLE, separator="\t", float_precision=6)
    return out


def draw_search(ax, table, search):
    pr_same = PR_SAME[search]
    ax.axhspan(pr_same, 1, color=BAND, zorder=0)
    ax.axhline(1, color="black", zorder=1)
    ax.axhline(step_mean(pr_same), color="black", linestyle=(0, (4, 2)), zorder=1)
    kept = table.filter((pl.col("search") == search) & (pl.col("filters") != "open")
                        & (pl.col("n_fp") >= MIN_FP))
    for column in ("run", "fitted"):
        part = kept.filter(pl.col("column") == column).sort("cutoff")
        ax.plot(part["cutoff"], part["ratio"], color=COLOUR[column], marker=MARKER[column],
                markersize=2, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("E-value cut-off")
    alphabet, ksize = search.split(".k")[0], search.split(".k")[1].split(".")[0]
    ax.text(0.03, 0.97, f"{alphabet}, k = {ksize}\nPr(same) = {pr_same:.2f}",
            transform=ax.transAxes, va="top", fontsize=6)


def legend_handles():
    return [
        Line2D([], [], color="black", label="1: hits per query = E-value cut-off"),
        Patch(color=BAND, label="Pr(same) to 1: where a calibrated whole-number score lands"),
        Line2D([], [], color="black", linestyle=(0, (4, 2)),
               label="its average, (1 - Pr(same)) / ln(1 / Pr(same))"),
        Line2D([], [], color=COLOUR["run"], marker="s", markersize=2,
               label="region_run_evalue (formula alone)"),
        Line2D([], [], color=COLOUR["fitted"], marker="o", markersize=2,
               label="region_run_fitted_evalue (kmerseek PR 173)"),
    ]


def draw(table):
    searches = [s for s in PR_SAME if s in set(table["search"])]
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 70, ncols=len(searches), sharey=True, squeeze=False)
    for ax, letter, search in zip(axs[0], "abc", searches):
        draw_search(ax, table, search)
        pf.panel_label(ax, letter)
    axs[0][0].set_ylabel("Different-fold hits per query / E-value cut-off")
    fig.legend(handles=legend_handles(), loc="outside upper center", ncol=2, frameon=False)
    pf.save(fig, FIGURE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", type=Path, required=True, help="folder of *.evalue_check.tsv files")
    a = ap.parse_args()
    pf.use_style()
    table = collect(a.collect)
    at1 = table.filter((pl.col("cutoff") - 1.0).abs() < 1e-9).sort("search", "filters", "column")
    with pl.Config(tbl_rows=30, tbl_cols=12):
        print(at1.select("search", "filters", "column", "n_fp", "fp_per_query", "step_mean"))
    draw(table)


if __name__ == "__main__":
    main()
