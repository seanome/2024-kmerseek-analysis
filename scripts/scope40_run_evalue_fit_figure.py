#!/usr/bin/env python3
"""SCOPe40: kmerseek's run E-value before and after a two-number fit, as tables and one figure.

Input: the <search>.run_evalue_fit.tsv and <search>.run_evalue_fit_check.tsv files of
nextflow-runs/scope40-hitlists/bin/scope40_run_evalue_fit.py (`make run-evalue-fit-sbatch` on
Sherlock), copied to a local folder.

  scope40_run_evalue_fit_figure.py --collect DIR

writes
  tables/scope40_run_evalue_fit.tsv          search, letters, seed, fitted_on_second_half, c, b, ...
  tables/scope40_run_evalue_fit_check.tsv    search, seed, cutoff, before, after, ...
  tables/scope40_run_evalue_fit_at_1.tsv     search, letters, before, after (per seed), c and b (mean of 6 fits)
  figures/scope40_run_evalue_before_after_fit_kmerseek_v050.{svg,png}

Decision rule, set before the run: fitting the run E-value inside kmerseek is worth building
if every search returns 0.5 to 2 different-fold hits per query at a fitted E-value of 1.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402
from scope40_fp_per_query import GROUP_COLOUR, MIN_FP, X_LABELS, X_TICKS  # noqa: E402

TABLES, FIGURES = REPO / "tables", REPO / "figures"
FIT, CHECK, AT1 = (TABLES / f"scope40_run_evalue_fit{s}.tsv" for s in ("", "_check", "_at_1"))
RULE = (0.5, 2.0)


def alphabet(search):
    return search.split(".k")[0]


def letters(search):
    return int(re.search(r"(\d+)$", alphabet(search)).group(1))


def collect(folder):
    fits, checks = [], []
    for p in sorted(folder.glob("*.run_evalue_fit.tsv")):
        search = p.name[: -len(".run_evalue_fit.tsv")]
        head = [pl.lit(search).alias("search"), pl.lit(letters(search)).alias("letters")]
        fits.append(pl.read_csv(p, separator="\t", schema_overrides={"c": pl.Float64, "b": pl.Float64})
                    .select(*head, pl.all()))
        checks.append(pl.read_csv(folder / f"{search}.run_evalue_fit_check.tsv", separator="\t")
                      .select(*head, pl.all()))
    fits, checks = pl.concat(fits), pl.concat(checks)
    one = checks.filter((pl.col("cutoff") - 1.0).abs() < 1e-9)
    at1 = (one.group_by("search", "letters", maintain_order=True)
           .agg(pl.col("before").first(), pl.col("after").min().alias("after_min"),
                pl.col("after").max().alias("after_max"), pl.col("n_fp_no_fit").max())
           .join(fits.group_by("search").agg(pl.col("c").mean(), pl.col("b").mean(),
                                             pl.col("c").min().alias("c_min"), pl.col("c").max().alias("c_max"),
                                             pl.col("c").null_count().alias("n_fits_missing")), on="search")
           .with_columns(((pl.col("after_min") >= RULE[0]) & (pl.col("after_max") <= RULE[1])).alias("passes"))
           .sort("letters", "search"))
    for d, path in ((fits, FIT), (checks, CHECK), (at1, AT1)):
        d.write_csv(path, separator="\t", float_precision=5)
    return fits, checks, at1


def square_axes(ax, title, letter, xlabel):
    line = np.array([1e-4, 1e4])
    ax.fill_between(line, line * 0.5, line * 2, color="#e6e6e6", linewidth=0, zorder=0)
    ax.plot(line, line, color="black", linewidth=0.5, zorder=1)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(0.001, 1000), ax.set_ylim(0.001, 1000)
    ax.set_xticks(X_TICKS, X_LABELS), ax.set_yticks(X_TICKS, X_LABELS)
    ax.minorticks_off()
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="center")
    pf.panel_label(ax, letter)


def draw(checks, at1):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 72, ncols=3)
    seed1 = checks.filter(pl.col("seed") == checks["seed"].min())
    panels = [("before", "n_fp_before", "Run E-value as kmerseek 0.5.0 reports it", "Reported run E-value cut-off"),
              ("after", "n_fp_after", "After the fit\n(two numbers per search, fitted on the other half)",
               "Fitted run E-value cut-off")]
    for ax, (col, n_col, title, xlabel), letter in zip(axs, panels, "ab"):
        square_axes(ax, title, letter, xlabel)
        for (search,), d in seed1.group_by("search", maintain_order=True):
            d = d.filter(pl.col(n_col) >= MIN_FP)
            ax.plot(d["cutoff"], d[col], linewidth=0.5, alpha=0.8, zorder=2,
                    color=GROUP_COLOUR[alphabet_size_group(alphabet(search))])
    axs[0].set_ylabel("Different-fold hits per query\nat or below the cut-off")

    ax = axs[2]
    rng = np.random.default_rng(1)
    for row in at1.iter_rows(named=True):
        x = row["letters"] * (1 + rng.uniform(-0.04, 0.04))  # nudged sideways so equal sizes do not hide each other
        colour = GROUP_COLOUR[alphabet_size_group(alphabet(row["search"]))]
        ax.plot([x, x], [row["c_min"], row["c_max"]], color=colour, linewidth=0.5)
        ax.plot([x], [row["c"]], "o", color=colour, markersize=3)
    ax.axhline(1, color="black", linewidth=0.5)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks([2, 3, 4, 6, 8, 12, 20], ["2", "3", "4", "6", "8", "12", "20"])
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.set_xlim(1.7, 24), ax.set_ylim(0.08, 2.5)
    ax.minorticks_off()
    ax.set_xlabel("Letters in the alphabet")
    ax.set_ylabel("Fitted multiplier c\n(1 = no correction needed)")
    ax.set_title("The correction each search needs", loc="center")
    pf.panel_label(ax, "c")

    handles = [Line2D([], [], color="black", linewidth=0.5, label="reported = measured (a, b); no correction (c)"),
               Patch(color="#e6e6e6", label="within 2-fold")]
    present = {alphabet_size_group(alphabet(s)) for s in at1["search"]}
    for g, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        if g in present:
            size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
            handles.append(Line2D([], [], color=GROUP_COLOUR[g], linewidth=0.5, marker="o", markersize=3,
                                  label=f"one kmerseek 0.5.0 search, alphabet with {size}"))
    handles.append(Line2D([], [], color="#666666", linewidth=0.5, label="c: range over 6 fits (3 splits, 2 halves)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    pf.save(fig, FIGURES / "scope40_run_evalue_before_after_fit_kmerseek_v050")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", type=Path, required=True)
    a = ap.parse_args()
    _, checks, at1 = collect(a.collect)
    pf.use_style()
    draw(checks, at1)
    pl.Config.set_tbl_rows(-1), pl.Config.set_fmt_str_lengths(50), pl.Config.set_float_precision(3)
    print(at1.select("search", "letters", "before", "after_min", "after_max", "c", "b", "n_fits_missing", "passes"))
    print(f"{int(at1['passes'].sum())} of {at1.height} searches pass the rule ({RULE[0]} to {RULE[1]} at a fitted E-value of 1)")


if __name__ == "__main__":
    main()
