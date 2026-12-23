#!/usr/bin/env python3
"""Supplementary figure for the composition-rule study (Figure 1d, spec section 5).

    plot_composition.py --tables data/figure1d-v7/lowcomplexity/composition \
        --regression data/figure1d-v7/lowcomplexity/regression/regression_cases.tsv \
        --out data/figure1d-v7/lowcomplexity/composition/composition_rules_scope40

Rows (one column per setting in rows a-c):
  a  recovery of family and superfamily relatives on real queries against chance hits per
     query on the seed-1 shuffled queries, as the step-adjusted run E-value cut-off moves
     from 0.001 to 10; one line per Pr(same) rule, a dot at E = 1
  b  chance hits per shuffled query at step-adjusted E <= 1, split by how much of the region
     that gives the pair its minimum SEG masks (more-masked side)
  c  chance hits per 1,000 regions searched, by A/k (agreeing positions / k), for
     region-scaled and region-length-scaled, regions SEG masks in part (filled) or not (open)
  d  the three notebook 344 decoy cases under each rule (raw run, step-adjusted run, KA with
     each rule's own fit), and held-out recovery at a matched 0.1 chance hits per query
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # fixed dates in SVG/PDF, so a rebuild writes the same bytes
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "notebooks"))
import pubfig as pf  # noqa: E402

SETTINGS = ["hp_lehninger2.k15.c2", "gbmr4.k13.c_max", "protein20.k4.c_max", "dayhoff6.k6.c_max"]
TITLES = {"hp_lehninger2.k15.c2": "hp_lehninger2, k = 15", "gbmr4.k13.c_max": "gbmr4, k = 13",
          "protein20.k4.c_max": "protein20, k = 4", "dayhoff6.k6.c_max": "dayhoff6, k = 6"}
RULES = ["pair", "region", "region-scaled", "region-length-scaled"]
ONE_HIT_GREY = "#7F7F7F"  # the 1-chance-hit-per-query line in row b
RULE_COLOUR = {"pair": "#000000", "region": "#56B4E9", "region-scaled": "#0072B2",
               "region-length-scaled": "#D55E00"}
SEG_COLOUR = {"0": "#D9D9D9", "(0,0.5)": "#E6C27A", ">=0.5": "#8C6D1F"}
SEG_LABEL = {"0": "SEG masks none of it", "(0,0.5)": "SEG masks under half", ">=0.5": "SEG masks half or more"}
SCORE_STYLE = {"raw": ("#CC79A7", "o", "raw run E-value"), "step": ("#E69F00", "^", "step-adjusted run E-value"),
               "ka": ("#009E73", "s", "Karlin-Altschul E-value")}
A_BINS = ["<1", "[1,1.25)", "[1.25,2)", "[2,4)", ">=4"]
MIN_REGIONS = 1000  # row c shows an A/k bin only when at least this many regions were searched in it
A_LABELS = ["<1", "1-1.25", "1.25-2", "2-4", "≥4"]
CASES = [("DSPP decoy x TBC1D10B", "DSPP decoy vs TBC1D10B"), ("elastin decoy x FMN2", "elastin decoy vs FMN2"),
         ("A0A0G2JKW9 decoy x SRSF11", "A0A0G2JKW9 decoy vs SRSF11")]
RULE_SHORT = {r: r for r in ["pair", "region", "region-scaled", "region-length-scaled"]}


def near(col, x):
    return (pl.col(col) - x).abs() < 1e-9 * max(1.0, abs(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, type=Path)
    ap.add_argument("--regression", required=True, type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hits = pl.read_csv(a.tables / "hits_lc.tsv", separator="\t", infer_schema_length=None)
    a_seg = pl.read_csv(a.tables / "bins_a_by_seg.tsv", separator="\t", infer_schema_length=None)
    mb = pl.read_csv(a.tables / "matched_burden.tsv", separator="\t", infer_schema_length=None)
    meta = json.loads((a.tables / "composition_meta.json").read_text())
    tot = meta["total_true_pairs"]
    nrel = tot["family"] + tot["superfamily"]
    reg = pl.read_csv(a.regression, separator="\t", infer_schema_length=None)

    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 168, nrows=4, ncols=4)
    col = "step_o"

    # ---- a: recovery against chance hits ----------------------------------------------------
    for j, s in enumerate(SETTINGS):
        ax = axs[0, j]
        for rule in RULES:
            sh = hits.filter((pl.col("query_set") == "shuffled_seed1") & (pl.col("setting") == s)
                             & (pl.col("rule") == rule) & (pl.col("score_col") == col)).sort("cutoff")
            re = hits.filter((pl.col("query_set") == "real") & (pl.col("setting") == s)
                             & (pl.col("rule") == rule) & (pl.col("score_col") == col)).sort("cutoff")
            if sh.height == 0 or re.height == 0:
                continue
            j2 = sh.select("cutoff", "false_hits_per_query").join(
                re.select("cutoff", (pl.col("sens_family") * tot["family"] + pl.col("sens_superfamily") * tot["superfamily"])
                          .alias("rel")), on="cutoff")
            x = j2["false_hits_per_query"].to_numpy()
            y = 100 * j2["rel"].to_numpy() / nrel
            ok = x > 0
            ax.plot(x[ok], y[ok], color=RULE_COLOUR[rule], label=rule)
            e1 = j2.filter(near("cutoff", 1.0))
            if e1.height and e1["false_hits_per_query"][0] > 0:
                ax.plot(e1["false_hits_per_query"][0], 100 * e1["rel"][0] / nrel, "o", color=RULE_COLOUR[rule], ms=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.set_xlabel("Chance hits per shuffled query")
        if j == 0:
            ax.set_ylabel("Family and superfamily\nrelatives found (%)")
        ax.set_title(TITLES[s])

    # ---- b: chance hits at E <= 1 split by SEG ----------------------------------------------
    for j, s in enumerate(SETTINGS):
        ax = axs[1, j]
        sub = hits.filter((pl.col("query_set") == "shuffled_seed1") & (pl.col("setting") == s)
                          & (pl.col("score_col") == col) & near("cutoff", 1.0))
        for i, rule in enumerate(RULES):
            r = sub.filter(pl.col("rule") == rule)
            if r.height == 0:
                continue
            bottom = 0.0
            for lab in ("0", "(0,0.5)", ">=0.5"):
                v = r[f"false_seg_{lab}_per_query"][0]
                ax.bar(i, v, bottom=bottom, color=SEG_COLOUR[lab], width=0.7, edgecolor=RULE_COLOUR[rule], linewidth=0.8)
                bottom += v
        ax.axhline(1.0, color=ONE_HIT_GREY, ls="--", lw=0.6)  # grey: black is the pair rule
        ax.set_xticks(range(len(RULES)), [RULE_SHORT[r] for r in RULES], rotation=30, ha="right", fontsize=5)
        if j == 0:
            ax.set_ylabel("Chance hits per shuffled\nquery at E ≤ 1")

    # ---- c: per 1,000 regions searched, by A/k and SEG --------------------------------------
    # Only region-scaled and region-length-scaled are drawn here. Rates above 0 go on a log axis;
    # a bin with 0 chance hits goes in a strip below it, so no value is moved onto the log scale.
    for j, s in enumerate(SETTINGS):
        ax = axs[2, j]
        strip = ax.inset_axes([0, -0.2, 1, 0.12], sharex=ax)
        sub = a_seg.filter((pl.col("query_set") == "shuffled_seed1") & (pl.col("setting") == s))
        series = 0
        for rule in ("region-scaled", "region-length-scaled"):
            r = sub.filter(pl.col("rule") == rule)
            for masked, fill in ((True, True), (False, False)):
                dx = (series - 1.5) * 0.1
                series += 1
                if r.height == 0:
                    continue
                rr = r.filter(pl.col("seg_bin").is_in(["(0,0.5)", ">=0.5"]) if masked else pl.col("seg_bin") == "0")
                g = rr.group_by("a_over_k").agg(pl.col("n_regions").sum(), pl.col("n_step_le1").sum())
                d = dict((k, (n, h)) for k, n, h in g.select("a_over_k", "n_regions", "n_step_le1").iter_rows())
                style = dict(color=RULE_COLOUR[rule], marker="o", ms=3, mfc=RULE_COLOUR[rule] if fill else "white")
                run_x, run_y = [], []
                for xi, b in enumerate(A_BINS):
                    if b not in d or d[b][0] < MIN_REGIONS:  # fewer regions: a rate per 1,000 is too coarse
                        hits = None
                    else:
                        hits = d[b][1]
                    if hits:
                        run_x.append(xi)
                        run_y.append(1000 * hits / d[b][0])
                        continue
                    if run_x:  # a line joins only neighbouring bins that both have hits
                        ax.plot(run_x, run_y, lw=0.8, **style)
                    run_x, run_y = [], []
                    if hits == 0:
                        strip.plot(xi + dx, 0, ls="none", **style)
                if run_x:
                    ax.plot(run_x, run_y, lw=0.8, **style)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        subs = (1.0, 2.0, 5.0) if math.log10(hi / lo) < 1.5 else (1.0,)  # short range: label 2 and 5 too
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xticks(range(len(A_BINS)))
        ax.set_xlim(-0.5, len(A_BINS) - 0.5)
        strip.set_ylim(-1, 1)
        strip.set_yticks([0], ["0 hits"])
        strip.set_xticks(range(len(A_BINS)), A_LABELS)
        strip.spines["top"].set_visible(False)
        strip.spines["right"].set_visible(False)
        strip.set_xlabel("Agreeing positions A / k")
        if j == 0:
            ax.set_ylabel("Chance hits per 1,000\nregions, E ≤ 1")

    # ---- d: notebook 344 decoys, and matched burden ------------------------------------------
    for j, (case, title) in enumerate(CASES):
        ax = axs[3, j]
        r = reg.filter((pl.col("case") == case) & (pl.col("kind") == "ownfit"))
        for xi, rule in enumerate(RULES):
            row = r.filter(pl.col("rule") == rule)
            if row.height == 0:
                continue
            row = row.row(0, named=True)
            for k, (key, dx) in {"raw": ("raw_run_evalue_rebuilt", -0.2), "step": ("step_adjusted_run_evalue", 0.0),
                                 "ka": ("ka_evalue", 0.2)}.items():
                v = row[key]
                c, m, _ = SCORE_STYLE[k]
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    ax.plot(xi + dx, 1e-20, marker="x", color="#999999", ms=3, ls="none")
                else:
                    ax.plot(xi + dx, v, marker=m, color=c, ms=3.5, ls="none")
        for t in (0.01, 1, 10):
            ax.axhline(t, color="#BBBBBB", lw=0.4, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-21, 1e8)
        ax.set_yticks([1e-20, 1e-15, 1e-10, 1e-5, 1, 1e5])
        ax.yaxis.set_major_formatter(lambda v, _: "1" if v == 1 else f"{v:.0e}".replace("e+0", "e").replace("e-0", "e-"))
        ax.minorticks_off()
        ax.set_xticks(range(len(RULES)), [RULE_SHORT[r] for r in RULES], rotation=30, ha="right", fontsize=5)
        ax.set_title(title)
        if j == 0:
            ax.set_ylabel("Decoy region E-value\n(hp_lehninger2, k = 19)")
    ax = axs[3, 3]
    sub = mb.filter((pl.col("score_col") == col) & (pl.col("burden_from") == "shuffled") & near("target_burden", 0.1))
    for j, s in enumerate(SETTINGS):
        for i, rule in enumerate(RULES):
            r = sub.filter((pl.col("setting") == s) & (pl.col("rule") == rule))
            if r.height == 0:
                continue
            v = 100 * (r["n_family"][0] + r["n_superfamily"][0]) / nrel
            ax.plot(j + (i - 1.5) * 0.15, v, "o", color=RULE_COLOUR[rule], ms=3)
    ax.set_xticks(range(len(SETTINGS)), [TITLES[s].split(",")[0] for s in SETTINGS], rotation=30, ha="right", fontsize=5)
    ax.set_ylabel("Relatives found (%), held out,\nat 0.1 chance hits per query")
    ax.set_ylim(bottom=0)
    ax.set_title("Step-adjusted E-value cut-off\nset on shuffled queries", fontsize=6)

    rule_h = [mlines.Line2D([], [], color=RULE_COLOUR[r], label=f"Pr(same) rule: {r}") for r in RULES]
    e1 = [mlines.Line2D([], [], color="#888888", marker="o", ls="none", ms=3,
                        label="a: nominal E = 1 (dot in the rule's colour)")]
    seg_h = [mlines.Line2D([], [], color=ONE_HIT_GREY, ls="--", lw=0.6, label="b: 1 chance hit per query")]
    seg_h += [mpatches.Patch(facecolor=SEG_COLOUR[k], edgecolor="#555555", label=f"b: {SEG_LABEL[k]}") for k in SEG_COLOUR]
    c_h = [mlines.Line2D([], [], ls="none", label="c: region-scaled and region-length-scaled only"),
           mlines.Line2D([], [], color="#555555", marker="o", ms=3, label="c: SEG masks part of the region"),
           mlines.Line2D([], [], color="#555555", marker="o", ms=3, mfc="white", label="c: SEG masks none of it (bins of ≥ 1,000 regions)")]
    d_h = [mlines.Line2D([], [], color=c, marker=m, ls="none", ms=3.5, label=f"d: {lab}") for c, m, lab in SCORE_STYLE.values()]
    d_h.append(mlines.Line2D([], [], color="#999999", marker="x", ls="none", ms=3, label="d: no Karlin-Altschul E-value for this region"))
    d_h.append(mlines.Line2D([], [], color="#BBBBBB", lw=0.6, label="d: E = 0.01, 1 and 10"))
    fig.legend(handles=rule_h + e1 + seg_h + c_h + d_h, loc="outside upper center", ncol=4, fontsize=5)
    for ax, letter in zip(axs[:, 0], "abcd"):
        pf.panel_label(ax, letter)
    with mpl.rc_context({"savefig.bbox": None, "svg.hashsalt": "figure1d-v7"}):  # page at the size asked for; fixed ids
        pf.save(fig, a.out, formats=("svg", "pdf", "png"))


if __name__ == "__main__":
    main()
