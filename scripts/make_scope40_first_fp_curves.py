#!/usr/bin/env python
"""SCOPe40 sensitivity up to the first false positive, drawn as the Foldseek and TEA papers draw it.

For each query, the hits are sorted best first. True positives (TP) are counted until the
first false positive (FP), a hit from a different fold. The query's sensitivity is
TPs found before that FP / TPs in the database. A curve is the queries sorted from highest
to lowest sensitivity; its area is the mean over queries, which the papers call the AUC.

  family       TP = same family
  superfamily  TP = same superfamily, different family
  fold         TP = same fold, different superfamily

Foldseek, MMseqs2, TEA and EBA come from the per-query .rocx files of the TEA paper
(Pantolini et al. 2026, bioRxiv 10.1101/2025.11.27.690975), unchanged. kmerseek 0.4.0 comes
from the per-query tables of the SCOPe40 pipeline (PR 107). The .rocx files divide by one
more than the possible TPs at superfamily and fold level (Foldseek's bench.noselfhit.awk),
so kmerseek is divided the same way here.

  python scripts/make_scope40_first_fp_curves.py --collect   # reads the sources, writes the table
  python scripts/make_scope40_first_fp_curves.py             # redraws from the committed table
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
ROCX = REPO / "data" / "tea_scope40_rocx_files"
HITLISTS = Path.home() / "data" / "scope" / "results-scope40-hitlists"
TABLE = REPO / "tables" / "scope40_first_fp_per_query_sensitivity.tsv.gz"
MEANS = REPO / "tables" / "scope40_first_fp_mean_sensitivity.tsv"
FIGURE = REPO / "figures" / "scope40_first_fp_curves_tea_rocx_and_kmerseek_v040"
LEVELS = ["family", "superfamily", "fold"]
ROCX_TOOLS = {"Foldseek": "foldseek", "EBA": "eba", "TEA": "tea_all", "MMseqs2": "mmseqs"}
KMERSEEK = {
    "kmerseek hsdm17 k=4": "kmerseek.hsdm17.k4.c_max",
    "kmerseek hydrophobic-polar k=16": "kmerseek.hp_thomas_dill2.k16.c2",
}


def read_rocx(name):
    path = ROCX / f"{name}.rocx"
    sep = "\t" if "\t" in path.open().readline() else ","
    return pl.read_csv(path, separator=sep)


def collect():
    frames = []
    for tool, name in ROCX_TOOLS.items():
        d = read_rocx(name).select(query="NAME", family="FAM", superfamily="SFAM", fold="FOLD")
        frames.append(d.unpivot(index="query", variable_name="level", value_name="sensitivity")
                      .with_columns(tool=pl.lit(tool)))
    queries = read_rocx("foldseek")["NAME"]
    for tool, name in KMERSEEK.items():
        d = pl.read_parquet(HITLISTS / f"{name}.per_query.parquet")
        plus = pl.when(pl.col("level") == "family").then(0).otherwise(1)
        d = d.with_columns(sensitivity=pl.col("n_tp_above_cut") / (pl.col("n_tp_possible") + plus))
        full = (pl.DataFrame({"query": queries}).join(pl.DataFrame({"level": LEVELS}), how="cross")
                .join(d.select("query", "level", "sensitivity"), on=["query", "level"], how="left")
                .with_columns(pl.col("sensitivity").fill_null(0).fill_nan(0), tool=pl.lit(tool)))
        frames.append(full)
    out = pl.concat([f.select("tool", "level", "query", "sensitivity") for f in frames])
    out = out.filter(pl.col("query").is_in(queries.implode()))
    out = out.with_columns(pl.col("sensitivity").round(6)).sort("tool", "level", "query")
    TABLE.parent.mkdir(exist_ok=True)
    import gzip
    with gzip.open(TABLE, "wb") as fh:
        out.write_csv(fh, separator="\t")
    means = (out.group_by("tool", "level").agg(n_queries=pl.len(), mean_sensitivity=pl.col("sensitivity").mean().round(4),
             n_queries_above_zero=(pl.col("sensitivity") > 0).sum())
             .pivot(on="level", index=["tool", "n_queries"], values=["mean_sensitivity", "n_queries_above_zero"]))
    means.sort("mean_sensitivity_family", descending=True).write_csv(MEANS, separator="\t")
    print(means.sort("mean_sensitivity_family", descending=True))


def draw():
    import numpy as np
    import pubfig as pf

    pf.use_style()
    import gzip
    with gzip.open(TABLE, "rb") as fh:
        d = pl.read_csv(fh.read(), separator="\t")
    colours = {
        "Foldseek": pf.OKABE_ITO["blue"], "EBA": pf.OKABE_ITO["orange"],
        "TEA": pf.OKABE_ITO["reddish_purple"], "MMseqs2": pf.OKABE_ITO["vermillion"],
        "kmerseek hsdm17 k=4": pf.OKABE_ITO["bluish_green"],
        "kmerseek hydrophobic-polar k=16": "black",
    }
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 68, ncols=3, sharey=True)
    for ax, level, letter in zip(axs, LEVELS, "abc"):
        for tool, colour in colours.items():
            s = d.filter((pl.col("tool") == tool) & (pl.col("level") == level))["sensitivity"].to_numpy()
            s = np.sort(s)[::-1]
            x = np.arange(1, len(s) + 1) / len(s)
            ax.plot(x, s, color=colour, lw=1, label=tool if level == "family" else None)
            ax.text(0.98, 0.97 - 0.07 * list(colours).index(tool), f"{s.mean():.3f}", color="black",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6)
            ax.plot([0.80, 0.86], [0.955 - 0.07 * list(colours).index(tool)] * 2, color=colour, lw=1.5,
                    transform=ax.transAxes)
        ax.text(0.98, 1.04, "mean", transform=ax.transAxes, ha="right", va="top", fontsize=6)
        ax.set_xlabel(f"Fraction of {len(s):,} queries\n{level}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        pf.panel_label(ax, letter)
    axs[0].set_ylabel("Sensitivity up to the first\nhit from a different fold")
    pf.shared_legend(fig, ncol=3)
    pf.save(fig, str(FIGURE), formats=("pdf", "svg", "png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    if p.parse_args().collect:
        collect()
    draw()
