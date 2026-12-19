#!/usr/bin/env python3
"""Why only 5,737 of the 15,177 SCOPe40 domains are benchmark queries.

Reads data/scope40/scope_domains_scope208_astral40.tsv (one row per domain of SCOPe 2.08,
ASTRAL 40% identity set; copied from Sherlock
$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope_domains.tsv) and
data/tea_scope40_rocx_files/foldseek.rocx (the per-query result file of Foldseek on this set).

The rule is the one in the Foldseek benchmark, bench.noselfhit.awk line 24
(github.com/steineggerlab/foldseek-analysis, scopbenchmark/scripts, commit e2adae2):
a domain is a query when
    famCnt > 1                    another domain in its family,
    sfamCnt - famCnt > 0          a domain in its superfamily but another family,
    foldCnt - sfamCnt > 0         a domain in its fold but another superfamily.
The same three tests are scope40_curves.py lines 79-81 (PR 232).

Writes figures/scope40_query_eligibility_scope208.{svg,png,pdf} and
tables/scope40_query_eligibility_counts.tsv.

Run: python scripts/scope40_query_eligibility.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import pubfig as pf  # noqa: E402

DOMAINS = ROOT / "data/scope40/scope_domains_scope208_astral40.tsv"
ROCX = ROOT / "data/tea_scope40_rocx_files/foldseek.rocx"
FOLDSEEK_201 = ROOT / "data/foldseek-analysis/scop_lookup.fix.tsv"
OUT = ROOT / "figures/scope40_query_eligibility_scope208"
TABLE = ROOT / "tables/scope40_query_eligibility_counts.tsv"

# One colour per kind of match, used in every panel.
FAMILY = pf.OKABE_ITO["blue"]
SUPERFAMILY = pf.OKABE_ITO["bluish_green"]
FOLD = pf.OKABE_ITO["orange"]
FALSE = pf.OKABE_ITO["vermillion"]
INK = "#222222"
PALE = "#E6E6E6"
MID = "#9A9A9A"

CLASS_NAMES = {
    "a": "All alpha proteins",
    "b": "All beta proteins",
    "c": "Alpha and beta proteins (a/b)",
    "d": "Alpha and beta proteins (a+b)",
    "e": "Multi-domain proteins (alpha and beta)",
    "f": "Membrane and cell surface proteins",
    "g": "Small proteins",
}

# The worked example. Names are from scop.berkeley.edu, SCOPe 2.08 (read 2026-12-19);
# protein and species from the ASTRAL 2.08 FASTA headers.
QUERY = "d1dlwa_"


def domain_table():
    d = pl.read_csv(DOMAINS, separator="\t")
    p = pl.col("scop_id").str.split(".")
    d = d.with_columns(
        p.list.slice(0, 2).list.join(".").alias("fold"),
        p.list.slice(0, 3).list.join(".").alias("sf"),
    )
    d = d.with_columns(
        (pl.len().over("scop_id") - 1).alias("famn"),
        (pl.len().over("sf") - 1).alias("sfn"),
        (pl.len().over("fold") - 1).alias("foldn"),
    )
    return d.with_columns(
        (pl.col("famn") > 0).alias("c1"),
        (pl.col("sfn") > pl.col("famn")).alias("c2"),
        (pl.col("foldn") > pl.col("sfn")).alias("c3"),
    ).with_columns((pl.col("c1") & pl.col("c2") & pl.col("c3")).alias("query"))


def fmt(n):
    return f"{n:,}"


def pct(a, b):
    return f"{100 * a / b:.0f}%"


def main():
    pf.use_style()
    d = domain_table()
    n = d.height
    assert n == 15_177, n
    rocx = set(pl.read_csv(ROCX, separator="\t")["NAME"])
    q = d.filter("query")
    qs = set(q["domain_id"])
    assert rocx <= qs, "foldseek.rocx has a query the rule does not allow"
    missing = d.filter(pl.col("query") & ~pl.col("domain_id").is_in(list(rocx)))
    two_chain = missing.filter(pl.col("domain_id").str.starts_with("g"))

    # one-chain queries whose only family partners are two-chain domains
    def partners_all_two_chain(row):
        fam = d.filter((pl.col("scop_id") == row["scop_id"]) & (pl.col("domain_id") != row["domain_id"]))
        return fam["domain_id"].str.starts_with("g").all()

    one_chain = missing.filter(~pl.col("domain_id").str.starts_with("g"))
    lost_partner = [r["domain_id"] for r in one_chain.iter_rows(named=True) if partners_all_two_chain(r)]
    other = [x for x in one_chain["domain_id"] if x not in lost_partner]

    s1, s2, s3 = (int(d[c].sum()) for c in ("c1", "c2", "c3"))
    s12 = int((d["c1"] & d["c2"]).sum())
    nq = q.height
    combos = d.group_by("c1", "c2", "c3").len().sort("len", descending=True)
    by_class = (d.group_by("scop_class").agg(pl.len().alias("n"), pl.col("query").sum().alias("q"))
                .sort("scop_class"))
    fs201 = set(pl.read_csv(FOLDSEEK_201, separator="\t", has_header=False)["column_1"])
    in_201 = len(rocx & fs201)

    # worked example counts
    ex = d.filter(pl.col("domain_id") == QUERY).row(0, named=True)
    n_fam, n_sf_other, n_fold_other = ex["famn"], ex["sfn"] - ex["famn"], ex["foldn"] - ex["sfn"]
    n_fold = ex["foldn"] + 1
    n_class_a = int(d.filter(pl.col("scop_class") == "a").height)
    n_other_fold_in_a = n_class_a - n_fold
    n_other_class = n - n_class_a
    assert (n_fam, n_sf_other, n_fold_other) == (4, 52, 5), (n_fam, n_sf_other, n_fold_other)

    # ---- counts table --------------------------------------------------------------
    rows = [
        ("all domains, SCOPe 2.08 ASTRAL 40%", n, n),
        ("check 1: another domain in the same family", s1, n),
        ("check 2: a domain in the same superfamily, other family", s2, n),
        ("check 3: a domain in the same fold, other superfamily", s3, n),
        ("checks 1 and 2", s12, n),
        ("checks 1, 2 and 3 (benchmark queries)", nq, n),
        ("benchmark queries in foldseek.rocx", len(rocx), n),
    ]
    for r in combos.iter_rows(named=True):
        tag = "".join("pass " if r[c] else "fail " for c in ("c1", "c2", "c3")).strip()
        rows.append((f"checks 1/2/3 = {tag.replace(' ', '/')}", r["len"], n))
    for r in by_class.iter_rows(named=True):
        rows.append((f"class {r['scop_class']} ({CLASS_NAMES[r['scop_class']]}): queries", r["q"], r["n"]))
    rows.append(("foldseek.rocx queries also in the Foldseek paper's SCOPe 2.01 40% set", in_201, len(rocx)))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["what", "count", "out_of"], orient="row").write_csv(TABLE, separator="\t")

    # ---- figure ----------------------------------------------------------------------
    W, H = pf.TWO_COLUMN_MM, 170
    fig = plt.figure(figsize=(W * pf.MM, H * pf.MM))

    def axes_mm(x, y, w, h):
        """Axes placed in mm from the top-left corner of the figure."""
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def heading(x, y, letter, text):
        """Panel letter and panel heading, placed in mm from the top-left corner."""
        if letter:
            fig.text(x / W, 1 - y / H, letter, fontsize=8, fontweight="bold", va="baseline")
        fig.text((x + 3.5) / W, 1 - y / H, text, fontsize=6.5, fontweight="bold", va="baseline")

    fig.text(2 / W, 1 - 2 / H, f"Why only {fmt(nq)} of the {fmt(n)} SCOPe40 domains are benchmark queries",
             fontsize=7.5, fontweight="bold", va="top")
    fig.text(2 / W, 1 - 6.5 / H,
             "A query with no partner at a level cannot be scored at that level, so the benchmark keeps "
             "only domains that have another domain at family, superfamily and fold level.",
             fontsize=6.5, va="top")

    # legend, before the marks
    handles = [
        Line2D([], [], ls="", marker="*", ms=6, mfc=INK, mec=INK, label="query domain"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc=FAMILY, mec="none", label="family match (same family)"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc=SUPERFAMILY, mec="none",
               label="superfamily match (same superfamily, other family)"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc=FOLD, mec="none",
               label="fold match (same fold, other superfamily)"),
        Line2D([], [], ls="", marker="o", ms=3.6, mfc=FALSE, mec="none", label="false match (other fold)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(1 / W, 1 - 10.5 / H), ncol=5,
               frameon=False, handletextpad=0.2, columnspacing=1.2, fontsize=6)

    # ---- panel a: nested levels, one real query -------------------------------------
    heading(2, 20.5, "a", f"The levels of SCOPe, and what counts as a match for one query, {QUERY}")
    ax = axes_mm(2, 22, 112, 71)
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 71)
    ax.axis("off")

    def box(x0, y0, x1, y1, label, edge=INK, ls="-", lw=0.6):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="none", ec=edge, ls=ls, lw=lw))
        ax.text(x0 + 1.2, y1 - 1.0, label, fontsize=6, va="top", ha="left")

    def dots(xs, ys, colour, size=3.4):
        ax.plot(xs, ys, ls="", marker="o", ms=size, mfc=colour, mec="none")

    small = dict(fontsize=5.3, va="top", ha="left", linespacing=1.15)
    box(0.5, 0.5, 111.5, 70.5, f"All {fmt(n)} domains in SCOPe 2.08, 40% identity set")
    box(3, 13, 109, 66.5, f"Class a: All alpha proteins ({fmt(n_class_a)} domains). "
        "The benchmark does not use class.", edge=MID, ls=(0, (3, 2)))
    box(6, 15.5, 90, 62.5, f"Fold a.1: Globin-like ({n_fold} domains)")
    box(9, 29, 87.5, 58, f"Superfamily a.1.1: Globin-like ({ex['sfn'] + 1} domains)")
    box(11.5, 31, 44, 53.5, f"Family a.1.1.1: Truncated\nhemoglobin ({ex['famn'] + 1} domains)")
    box(9, 17.5, 87.5, 27, f"Superfamily a.1.2: alpha-helical ferredoxin ({n_fold_other} domains)")

    # family: the query and its 4 partners
    ax.plot([15], [44], ls="", marker="*", ms=7, mfc=INK, mec=INK)
    dots([21, 24, 27, 30], [44] * 4, FAMILY)
    ax.text(13, 40.5, f"query {QUERY}: Paramecium\nhemoglobin. 4 family matches,\n"
            "e.g. d2gkma_ (M. tuberculosis HbN)", **small)
    # superfamily, other families: 52 domains, 13 x 4
    xs = [48 + 3 * (i % 13) for i in range(n_sf_other)]
    ys = [52 - 3 * (i // 13) for i in range(n_sf_other)]
    dots(xs, ys, SUPERFAMILY)
    ax.text(47, 40, f"{n_sf_other} superfamily matches in 4 other\nfamilies, e.g. d1naza_ sperm whale\n"
            "myoglobin (a.1.1.2 Globins)", **small)
    # fold, other superfamily: 5 domains
    dots([12.5 + 3 * i for i in range(n_fold_other)], [21] * n_fold_other, FOLD)
    ax.text(28.5, 22.3, f"{n_fold_other} fold matches, e.g. d1kf6b1 E. coli fumarate reductase (a.1.2.1)",
            **small)
    # other folds in class a
    ox = [94, 98, 102, 106] * 3
    oy = [56] * 4 + [52] * 4 + [48] * 4
    dots(ox, oy, FALSE)
    ax.text(100, 44, f"{fmt(n_other_fold_in_a)} in\nother alpha\nfolds", fontsize=5.3, va="top", ha="center")
    # other classes
    dots([5 + 4 * i for i in range(10)], [7.5] * 10, FALSE)
    ax.text(45, 8.8, f"{fmt(n_other_class)} in other classes, e.g. d2vb1a_ chicken lysozyme\n"
            "(class d, fold d.2 Lysozyme-like)", **small)
    ax.text(109, 2.0, f"false matches for {QUERY}: {fmt(n_other_fold_in_a)} + {fmt(n_other_class)} = "
            f"{fmt(n - n_fold)}", fontsize=5.3, ha="right", va="bottom")

    # ---- panel a, right: the three checks and how hits are counted -----------------
    ax2 = axes_mm(119, 22, 62, 71)
    ax2.set_xlim(0, 62)
    ax2.set_ylim(0, 71)
    ax2.axis("off")
    ax2.text(0, 70, f"Three checks, each on its own ({QUERY} shown)", fontsize=6.5, fontweight="bold",
             va="top")
    checks = [
        ("1", "Another domain in the same family?", n_fam, FAMILY),
        ("2", "A domain in the same superfamily,\nbut another family?", n_sf_other, SUPERFAMILY),
        ("3", "A domain in the same fold,\nbut another superfamily?", n_fold_other, FOLD),
    ]
    for i, (num, text, k, col) in enumerate(checks):
        y = 62 - 8 * i
        ax2.plot([1.6], [y], ls="", marker="o", ms=6.5, mfc=col, mec="none")
        ax2.text(1.6, y, num, fontsize=6, color="white", fontweight="bold", ha="center", va="center")
        ax2.text(4.5, y, text, fontsize=6, va="center")
        ax2.text(61, y, f"yes ({k})", fontsize=6, va="center", ha="right")
    ax2.text(0, 38, "Yes to all three: a benchmark query.", fontsize=6, va="center", fontweight="bold")

    ax2.text(0, 31, "How the benchmark scores a query's hits", fontsize=6.5, fontweight="bold", va="top")
    ax2.text(0, 26, "Hits in rank order, best score first:", fontsize=5.6, va="center")
    seq = [FAMILY, FAMILY, SUPERFAMILY, FOLD, SUPERFAMILY, FALSE, FAMILY, SUPERFAMILY, FOLD, FALSE]
    stop = seq.index(FALSE)
    for i, c in enumerate(seq):
        x = 2 + 4.2 * i
        if i <= stop:
            ax2.plot([x], [21.5], ls="", marker="o", ms=4.2, mfc=c, mec="none")
        else:
            ax2.plot([x], [21.5], ls="", marker="o", ms=4.2, mfc="white", mec=MID, mew=0.6)
        ax2.text(x, 18.3, str(i + 1), fontsize=5, ha="center", va="center", color="#555555")
    xs_ = 2 + 4.2 * stop + 2.1
    ax2.plot([xs_, xs_], [16.5, 24], lw=0.7, ls=(0, (2, 1.5)), color=INK)
    ax2.text(xs_ + 1, 14.5, "stop at the first false match", fontsize=5.3, va="center")
    ax2.plot([40.5], [26], ls="", marker="o", ms=4.2, mfc="white", mec=MID, mew=0.6)
    ax2.text(42.3, 26, "= not counted", fontsize=5.6, va="center")
    ax2.text(0, 10.5,
             "Score at each level = matches found before the stop\n"
             "÷ matches that exist at that level (Foldseek's script\n"
             "adds 1 to this at superfamily and fold level). With none\n"
             "that exist, there is nothing to find: no score.",
             fontsize=5.6, va="top")

    # ---- panel b: each check alone ---------------------------------------------------
    heading(2, 101, "b", f"Domains passing each check, of all {fmt(n)} (pale bar)")
    axb = axes_mm(46, 104, 40, 25)
    bars = [
        ("1. Another domain in the same family", s1, FAMILY),
        ("2. Same superfamily, other family", s2, SUPERFAMILY),
        ("3. Same fold, other superfamily", s3, FOLD),
        ("Passes 1, 2 and 3: benchmark queries", nq, INK),
        ("Queries in Foldseek's foldseek.rocx", len(rocx), INK),
    ]
    for i, (lab, k, col) in enumerate(bars):
        axb.barh(i, n, color=PALE, height=0.68, lw=0)
        axb.barh(i, k, color=col, height=0.68, lw=0)
        axb.text(n + 250, i, f"{fmt(k)} of {fmt(n)} ({pct(k, n)})", fontsize=5.6, va="center")
    axb.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=6)
    axb.set_ylim(len(bars) - 0.5, -0.5)
    axb.set_xlim(0, n)
    axb.set_xticks([0, 5000, 10000, 15177], ["0", "5,000", "10,000", "15,177"])
    axb.set_xlabel("Domains (n)")
    axb.tick_params(axis="y", length=0)
    axb.spines["left"].set_visible(False)

    # ---- panel c: every domain in exactly one row -------------------------------------
    heading(119, 101, "c", f"Each domain in one row; rows add to {fmt(int(combos['len'].sum()))}")
    fig.text(122.5 / W, 1 - 102.6 / H, "Columns are checks 1, 2, 3: coloured dot = passes, × = fails.\nGrey bar = not a query.", fontsize=5.6,
             va="top")
    axm = axes_mm(121, 112, 13, 18.5)
    axc = axes_mm(135, 112, 26, 18.5)
    combos_l = list(combos.iter_rows(named=True))
    for i, r in enumerate(combos_l):
        passes = [r["c1"], r["c2"], r["c3"]]
        for j, (ok, col) in enumerate(zip(passes, (FAMILY, SUPERFAMILY, FOLD))):
            if ok:
                axm.plot([j], [i], ls="", marker="o", ms=3.6, mfc=col, mec="none")
            else:
                axm.plot([j], [i], ls="", marker="x", ms=3.0, mec=MID, mew=0.7)
        allok = all(passes)
        axc.barh(i, r["len"], color=INK if allok else MID, height=0.68, lw=0)
        axc.text(r["len"] + 120, i, fmt(r["len"]) + ("  queries" if allok else ""),
                 fontsize=5.6, va="center")
    for ax_ in (axm, axc):
        ax_.set_ylim(len(combos_l) - 0.5, -0.5)
    axm.set_xlim(-0.6, 2.6)
    axm.set_xticks([0, 1, 2], ["1", "2", "3"])
    axm.xaxis.set_ticks_position("top")
    axm.tick_params(length=0)
    axm.set_yticks([])
    for sp in axm.spines.values():
        sp.set_visible(False)
    for i in range(len(combos_l)):
        axm.axhline(i, color="#DDDDDD", lw=0.3, zorder=0)
    axc.set_yticks([])
    axc.spines["left"].set_visible(False)
    axc.set_xlim(0, 6000)
    axc.set_xticks([0, 2000, 4000, 6000], ["0", "2,000", "4,000", "6,000"])
    axc.set_xlabel("Domains (n)")

    # ---- panel d: by class -----------------------------------------------------------
    heading(2, 140, "d", "Benchmark queries (black) of all domains (pale), by SCOPe class")
    axd = axes_mm(50, 143, 36, 17)
    cl = list(by_class.iter_rows(named=True))
    for i, r in enumerate(cl):
        axd.barh(i, r["n"], color=PALE, height=0.7, lw=0)
        axd.barh(i, r["q"], color=INK, height=0.7, lw=0)
        axd.text(r["n"] + 80, i, f"{fmt(r['q'])} of {fmt(r['n'])} ({pct(r['q'], r['n'])})", fontsize=5.4,
                 va="center")
    axd.set_yticks(range(len(cl)), [f"{r['scop_class']}  {CLASS_NAMES[r['scop_class']]}" for r in cl],
                   fontsize=5.6)
    axd.set_ylim(len(cl) - 0.5, -0.5)
    axd.set_xlim(0, 4500)
    axd.set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
    axd.set_xlabel("Domains (n)", labelpad=1)
    axd.tick_params(axis="y", length=0)
    axd.spines["left"].set_visible(False)

    # ---- panel e: the 24 missing from foldseek.rocx ----------------------------------
    heading(119, 140, "e", f"{fmt(nq)} queries, {fmt(len(rocx))} in foldseek.rocx: the {missing.height} missing")

    def wrap(ids, per_line):
        return "\n".join(", ".join(ids[i:i + per_line]) for i in range(0, len(ids), per_line))

    tc = sorted(two_chain["domain_id"].to_list())
    txt = (f"{len(tc)} two-chain domains (named g…), not in Foldseek's domain list:\n"
           f"{wrap(tc, 6)}\n\n"
           f"{len(lost_partner)} whose only family partners are those g… domains:\n"
           f"{wrap(sorted(lost_partner), 6)}\n\n"
           f"{len(other)} other: {', '.join(other)} (family a.102.4.0), not in Foldseek's list;\n"
           f"reason not known. TEA's tea_all.rocx and eba.rocx keep all {fmt(nq)}.")
    fig.text(122.5 / W, 1 - 143 / H, txt, fontsize=5.4, va="top", linespacing=1.25)

    fig.text(2 / W, 1.2 / H,
             f"Not the Foldseek paper's set: it used SCOPe 2.01 at 40% ({fmt(len(fs201))} domains); "
             f"{fmt(in_201)} of our {fmt(len(rocx))} queries are in it. Each check is computed on its own "
             f"over all {fmt(n)} domains, as bench.noselfhit.awk line 24 does.",
             fontsize=5.4, va="bottom", color="#444444")
    pf.save(fig, OUT, formats=("svg", "png", "pdf"))

    print(f"domains {n}; check1 {s1}; check2 {s2}; check3 {s3}; 1&2 {s12}; all {nq}; rocx {len(rocx)}")
    print("missing two-chain", tc)
    print("missing lost partner", sorted(lost_partner))
    print("missing other", other)
    print("in SCOPe 2.01 set", in_201)


if __name__ == "__main__":
    main()
