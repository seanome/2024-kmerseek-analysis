#!/usr/bin/env python
"""kmerseek alphabets on the SCOPe40 panels of Foldseek's Fig. 2a and TEA's Fig. 2A, B and F.

a, b  Sensitivity up to the first false positive (a hit from a different fold), per query,
      queries sorted from highest to lowest: family (a) and superfamily (b). Other tools are
      the TEA paper's per-query .rocx files, unchanged. kmerseek 0.4.0 has per-query tables
      for 9 of its 19 alphabets (results-scope40-hitlists on Sherlock, PR 107's searches);
      each alphabet is drawn at the k with its highest family mean among the tables kept.
      kmerseek is divided as the .rocx files are (one more than the possible true positives
      at superfamily level).
c     Family mean + superfamily mean against the number of letters, for all 19 alphabets,
      each at its best search (tables/scope40_results_section_auc.tsv). These means divide
      superfamily by the possible true positives, without the extra one, so they sit
      slightly higher than the curves in b.

  python scripts/make_scope40_alphabets_like_foldseek_tea_fig2.py --collect
  python scripts/make_scope40_alphabets_like_foldseek_tea_fig2.py
"""
import argparse
import gzip
import re
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
ROCX = REPO / "data" / "tea_scope40_rocx_files"
HITLISTS = Path.home() / "data" / "scope" / "results-scope40-hitlists"
TABLE = REPO / "tables" / "scope40_alphabets_per_query_sensitivity.tsv.gz"
SUMS = REPO / "tables" / "scope40_alphabets_family_plus_superfamily.tsv"
BEST = REPO / "tables" / "scope40_results_section_auc.tsv"
FIGURE = REPO / "figures" / "scope40_kmerseek_v040_alphabets_like_foldseek_tea_fig2"
LEVELS = ["family", "superfamily"]
CURVE_LEVELS = ["family", "superfamily", "fold"]
GRID = REPO / "figures" / "scope40_kmerseek_v040_alphabets_auroc1_and_weighted_roc_grid"
ROCX_TOOLS = {"EBA": "eba", "Foldseek": "foldseek", "TEA": "tea_all", "3Di (sensitive)": "3Di_sensitive",
              "MMseqs2": "mmseqs"}


def letters(alphabet):
    return int(re.search(r"(\d+)$", alphabet).group(1))


def read_rocx(name):
    path = ROCX / f"{name}.rocx"
    sep = "\t" if "\t" in path.open().readline() else ","
    return pl.read_csv(path, separator=sep)


def collect():
    queries = read_rocx("foldseek")["NAME"]
    frames = []
    for tool, name in ROCX_TOOLS.items():
        d = read_rocx(name).select(query="NAME", family="FAM", superfamily="SFAM", fold="FOLD")
        d = d.filter(pl.col("query").is_in(queries.implode()))
        frames.append(d.unpivot(index="query", variable_name="level", value_name="sensitivity")
                      .with_columns(tool=pl.lit(tool), alphabet=pl.lit(None, dtype=pl.Utf8),
                                    search=pl.lit(None, dtype=pl.Utf8)))
    per_alphabet = {}
    for path in sorted(HITLISTS.glob("kmerseek.*.per_query.parquet")):
        alphabet, k, setting = path.name.split(".")[1:4]
        d = pl.read_parquet(path).filter(pl.col("level").is_in(CURVE_LEVELS))
        plus = pl.when(pl.col("level") == "family").then(0).otherwise(1)
        d = d.with_columns(sensitivity=pl.col("n_tp_above_cut") / (pl.col("n_tp_possible") + plus))
        full = (pl.DataFrame({"query": queries}).join(pl.DataFrame({"level": CURVE_LEVELS}), how="cross")
                .join(d.select("query", "level", "sensitivity"), on=["query", "level"], how="left")
                .with_columns(pl.col("sensitivity").fill_null(0).fill_nan(0), tool=pl.lit("kmerseek"),
                              alphabet=pl.lit(alphabet), search=pl.lit(f"{k} {setting}")))
        fam = full.filter(pl.col("level") == "family")["sensitivity"].mean()
        if alphabet not in per_alphabet or fam > per_alphabet[alphabet][0]:
            per_alphabet[alphabet] = (fam, full)
    frames += [f for _, f in per_alphabet.values()]
    cols = ["tool", "alphabet", "search", "level", "query", "sensitivity"]
    out = pl.concat([f.select(cols) for f in frames]).with_columns(pl.col("sensitivity").round(6))
    with gzip.open(TABLE, "wb") as fh:
        out.sort("tool", "alphabet", "level", "query").write_csv(fh, separator="\t")

    best = pl.read_csv(BEST, separator="\t").filter(pl.col("alphabet").is_not_null() & (pl.col("n_searches").is_null() | (pl.col("n_searches") <= 1)))
    best = best.filter(pl.col("level").is_in(LEVELS) & (pl.col("queries") == "real"))
    wide = best.pivot(on="level", index=["alphabet", "ksize", "setting"], values="auc")
    wide = wide.with_columns(n_letters=pl.col("alphabet").map_elements(letters, return_dtype=pl.Int64),
                             family_plus_superfamily=(pl.col("family") + pl.col("superfamily")).round(4))
    kept = set(per_alphabet)
    wide = wide.with_columns(per_query_table_kept=pl.col("alphabet").is_in(list(kept)))
    wide.sort("n_letters", "alphabet").write_csv(SUMS, separator="\t")
    print(wide.sort("n_letters", "alphabet"))


def draw():
    import matplotlib as mpl
    import numpy as np
    import pubfig as pf
    import seaborn as sns

    pf.use_style()
    with gzip.open(TABLE, "rb") as fh:
        d = pl.read_csv(fh.read(), separator="\t")
    sums = pl.read_csv(SUMS, separator="\t")
    other = {"EBA": pf.OKABE_ITO["orange"], "Foldseek": "black", "TEA": pf.OKABE_ITO["reddish_purple"],
             "3Di (sensitive)": pf.OKABE_ITO["yellow"], "MMseqs2": pf.OKABE_ITO["vermillion"]}
    cmap = sns.color_palette("crest", as_cmap=True)
    norm = mpl.colors.LogNorm(2, 20)
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 72, ncols=3)
    kmer = (d.filter(pl.col("tool") == "kmerseek").select("alphabet", "search").unique()
            .with_columns(n=pl.col("alphabet").map_elements(letters, return_dtype=pl.Int64)).sort("n", "alphabet"))
    for ax, level, letter in zip(axs[:2], LEVELS, "ab"):
        for tool, colour in other.items():
            s = np.sort(d.filter((pl.col("tool") == tool) & (pl.col("level") == level))["sensitivity"].to_numpy())[::-1]
            ax.plot(np.arange(1, len(s) + 1) / len(s), s, color=colour, lw=1, label=tool if level == "family" else None)
        for alphabet, search, n in kmer.iter_rows():
            s = np.sort(d.filter((pl.col("alphabet") == alphabet) & (pl.col("level") == level))["sensitivity"].to_numpy())[::-1]
            ax.plot(np.arange(1, len(s) + 1) / len(s), s, color=cmap(norm(n)), lw=1,
                    label=f"{alphabet} k={search.split()[0][1:]}" if level == "family" else None)
        ax.set_xlabel(f"Fraction of {len(s):,} queries")
        ax.set_ylabel(f"{level.capitalize()} sensitivity\nup to the first different-fold hit")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(f"{level.capitalize()} (AUROC1)")
        pf.panel_label(ax, letter)
    ax = axs[2]
    for tool, colour in other.items():
        y = sum(d.filter((pl.col("tool") == tool) & (pl.col("level") == lv))["sensitivity"].mean() for lv in LEVELS)
        ax.axhline(y, color=colour, lw=1, ls=(0, (4, 2)))
    for row in sums.iter_rows(named=True):
        ax.plot(row["n_letters"], row["family_plus_superfamily"], "o", ms=3.5, color=cmap(norm(row["n_letters"])),
                mec="black", mew=0.4,
                mfc=cmap(norm(row["n_letters"])) if row["per_query_table_kept"] else "white")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 5, 6, 8, 12, 20])
    ax.set_xticks([], minor=True)
    ax.set_xticklabels(["2", "3", "4", "5", "6", "8", "12", "20"])
    ax.set_xlabel("Letters in the alphabet")
    ax.set_ylabel("Family mean +\nsuperfamily mean")
    ax.set_ylim(0, 1.5)
    ax.plot([], [], "o", ms=3.5, color="white", mec="black", mew=0.3, label="c: alphabet with no curve in a, b")
    ax.plot([], [], color="grey", lw=1, ls=(0, (4, 2)), label="c: other tool, in its colour")
    ax.set_title("Family + superfamily (AUROC1)")
    pf.panel_label(ax, "c")
    pf.shared_legend(fig, ncol=5)
    pf.save(fig, str(FIGURE), formats=("pdf", "svg", "png"))


def draw_grid():
    """Foldseek Fig. 2a, b layout: one column per level, AUROC1 on top, weighted ROC below.

    A panel with no data says what is missing instead of being left out, so the figure
    shows what the next run has to keep.
    """
    import matplotlib as mpl
    import numpy as np
    import pubfig as pf
    import seaborn as sns

    pf.use_style()
    with gzip.open(TABLE, "rb") as fh:
        d = pl.read_csv(fh.read(), separator="\t")
    other = {"EBA": pf.OKABE_ITO["orange"], "Foldseek": "black", "TEA": pf.OKABE_ITO["reddish_purple"],
             "3Di (sensitive)": pf.OKABE_ITO["yellow"], "MMseqs2": pf.OKABE_ITO["vermillion"]}
    cmap = sns.color_palette("crest", as_cmap=True)
    norm = mpl.colors.LogNorm(2, 20)
    kmer = (d.filter(pl.col("tool") == "kmerseek").select("alphabet", "search").unique()
            .with_columns(n=pl.col("alphabet").map_elements(letters, return_dtype=pl.Int64)).sort("n", "alphabet"))
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 105, nrows=2, ncols=4)
    missing_top = "No per-query class scores:\nthe other tools' files stop at fold,\nand kmerseek's kept hits stop at\nthe first different-fold hit"
    missing_bottom = "Needs every hit of every query.\nkmerseek's hit lists were deleted\nafter scoring; the other tools'\nfiles hold scores only"
    for j, level in enumerate(["family", "superfamily", "fold", "class"]):
        ax = axs[0, j]
        ax.set_title(f"{level.capitalize()} (AUROC1)")
        if level in CURVE_LEVELS:
            for tool, colour in other.items():
                s = np.sort(d.filter((pl.col("tool") == tool) & (pl.col("level") == level))["sensitivity"].to_numpy())[::-1]
                ax.plot(np.arange(1, len(s) + 1) / len(s), s, color=colour, lw=1, label=tool if j == 0 else None)
            for alphabet, search, n in kmer.iter_rows():
                s = np.sort(d.filter((pl.col("alphabet") == alphabet) & (pl.col("level") == level))["sensitivity"].to_numpy())[::-1]
                ax.plot(np.arange(1, len(s) + 1) / len(s), s, color=cmap(norm(n)), lw=1,
                        label=f"{alphabet} k={search.split()[0][1:]}" if j == 0 else None)
        else:
            ax.text(0.5, 0.5, missing_top, transform=ax.transAxes, ha="center", va="center", fontsize=5.5, color="#555555")
        ax.set_xlabel("Fraction of queries")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax = axs[1, j]
        ax.set_title(f"{level.capitalize()} (weighted ROC)")
        ax.text(0.5, 0.5, missing_bottom, transform=ax.transAxes, ha="center", va="center", fontsize=5.5, color="#555555")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axs[0, 0].set_ylabel("Sensitivity up to the 1st FP")
    axs[1, 0].set_ylabel("Precision")
    for ax, letter in zip(axs.flat, "abcdefgh"):
        pf.panel_label(ax, letter)
    pf.shared_legend(fig, ncol=5)
    pf.save(fig, str(GRID), formats=("pdf", "svg", "png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    if p.parse_args().collect:
        collect()
    draw()
    draw_grid()
