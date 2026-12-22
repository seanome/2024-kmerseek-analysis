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
The same three tests are nextflow-runs/scope40-hitlists/bin/scope40_curves.py lines 80-81
(counts on lines 73-75) at commit d09b7253 (PR 232 head).

Writes figures/scope40_query_eligibility_scope208.{svg,png,pdf} and
tables/scope40_query_eligibility_counts.tsv.

Run: python scripts/scope40_query_eligibility.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.lines import Line2D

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
    "f": "Membrane and cell surface proteins and peptides",
    "g": "Small proteins",
}

# The worked example. Names are from scop.berkeley.edu, SCOPe 2.08 (read 2026-12-19);
# protein and species from the ASTRAL 2.08 FASTA headers.
QUERY = "d1dlwa_"


def domain_table(d=None):
    if d is None:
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
    nq_all = q.height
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

    # ---- checks behind sentences in the doc and in panel e ----------------------------
    # 48 two-chain domains in the table; with them and d6a1ia1 removed, the rule gives
    # exactly the names in each of the four rocx files that have 5,713 rows.
    all_two_chain = d.filter(pl.col("domain_id").str.starts_with("g"))["domain_id"].to_list()
    assert len(all_two_chain) == 48, len(all_two_chain)
    assert other == ["d6a1ia1"], other
    removed = set(all_two_chain) | set(other)
    assert len(removed) == 49, len(removed)
    base = pl.read_csv(DOMAINS, separator="\t").filter(~pl.col("domain_id").is_in(list(removed)))
    q_without = set(domain_table(base).filter("query")["domain_id"])
    for name in ("foldseek", "mmseqs", "3Di_exact", "3Di_sensitive"):
        names = pl.read_csv(ROCX.parent / f"{name}.rocx", separator="\t")["NAME"]
        assert names.len() == 5_713 and set(names) == q_without, name
    # TEA's tea_all.rocx and eba.rocx keep all 5,737 queries.
    for name, sep in (("tea_all", ","), ("eba", "\t")):  # tea_all.rocx is comma-separated
        names = pl.read_csv(ROCX.parent / f"{name}.rocx", separator=sep)["NAME"]
        assert names.len() == nq_all and set(names) == qs, name
    # foldseek.rocx gives d6a1ia1's family a.102.4.0 a count of 3 (self included); ours is 4.
    rocx_tab = pl.read_csv(ROCX, separator="\t")
    assert set(rocx_tab.filter(pl.col("SCOP") == "a.102.4.0")["FAMCNT"]) == {3}
    assert d.filter(pl.col("scop_id") == "a.102.4.0").height == 4
    # Class e: 74 folds, each with one superfamily, so check 3 always fails.
    e_folds = d.filter(pl.col("scop_class") == "e").group_by("fold").agg(pl.col("sf").n_unique())
    assert e_folds.height == 74 and (e_folds["sf"] == 1).all(), e_folds
    # d3ctaa2: family of 2, superfamily of 6; foldseek.rocx scores 0.4 at superfamily level.
    ex2 = rocx_tab.filter(pl.col("NAME") == "d3ctaa2").row(0, named=True)
    assert (ex2["SCOP"], ex2["FAMCNT"], ex2["SFAMCNT"], ex2["SFAM"]) == ("b.43.5.2", 2, 6, 0.4), ex2

    s1, s2, s3 = (int(d[c].sum()) for c in ("c1", "c2", "c3"))
    s12 = int((d["c1"] & d["c2"]).sum())
    nq = q.height
    combos = d.group_by("c1", "c2", "c3").len().sort("len", descending=True)
    by_class = (d.group_by("scop_class").agg(pl.len().alias("n"), pl.col("query").sum().alias("q"))
                .sort("scop_class"))
    fs201_tab = pl.read_csv(
        FOLDSEEK_201, separator="\t", has_header=False, new_columns=["domain_id", "scop_id"]
    )
    assert fs201_tab.height == 11_211, fs201_tab.height
    fs201 = set(fs201_tab["domain_id"])
    assert len(fs201) == 11_211, len(fs201)
    in_201 = len(rocx & fs201)
    # Of those shared names, the ones whose SCOPe code differs between 2.01 and 2.08.
    codes = (fs201_tab.rename({"scop_id": "scop_201"})
             .join(d.select("domain_id", "scop_id", "sf"), on="domain_id")
             .filter(pl.col("domain_id").is_in(list(rocx))))
    assert codes.height == in_201, codes.height
    moved = codes.filter(pl.col("scop_201") != pl.col("scop_id")).sort("domain_id")
    same_sf = moved.filter(pl.col("scop_201").str.split(".").list.slice(0, 3).list.join(".") == pl.col("sf"))
    other_sf = moved.filter(~pl.col("domain_id").is_in(same_sf["domain_id"].to_list()))
    assert (moved.height, same_sf.height, other_sf.height) == (12, 10, 2), (moved, same_sf, other_sf)
    assert dict(other_sf.select("domain_id", "scop_201").iter_rows()) == {
        "d1ayoa_": "b.2.4.1", "d1rz4a2": "a.118.1.18"}, other_sf
    assert dict(other_sf.select("domain_id", "scop_id").iter_rows()) == {
        "d1ayoa_": "b.1.29.1", "d1rz4a2": "a.118.8.9"}, other_sf

    # worked example counts
    ex = d.filter(pl.col("domain_id") == QUERY).row(0, named=True)
    n_fam, n_sf_other, n_fold_other = ex["famn"], ex["sfn"] - ex["famn"], ex["foldn"] - ex["sfn"]
    n_fold = ex["foldn"] + 1
    n_auto_q = int(q.filter(pl.col("scop_id").str.ends_with(".0")).height)
    assert n_auto_q == 2157, n_auto_q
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
    rows.append(("of those, SCOPe code differs between 2.01 and 2.08", moved.height, in_201))
    rows.append(("code differs, same superfamily in both releases", same_sf.height, moved.height))
    rows.append(("code differs, superfamily or fold changed", other_sf.height, moved.height))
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

    # ---- panel a: the SCOPe levels, with the lineage of one real query --------------
    heading(2, 20.5, "a", f"The levels of SCOPe 2.08, with the lineage of one query, {QUERY}")
    ax = axes_mm(2, 22, 112, 71)
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 71)
    ax.axis("off")
    grey_text = "#555555"
    ax.text(0, 70.5, "Level", fontsize=6, fontweight="bold", va="top")
    ax.text(0, 67.6, "and its use in the benchmark", fontsize=5.3, va="top", color=grey_text)
    ax.text(26, 70.5, f"Bold: the lineage of {QUERY}. Regular: some other members.", fontsize=5.6, va="top")

    # (level, benchmark use: (marker, colour, text), nodes: [(label, x, on lineage)])
    levels = [
        ("Root", ("o", FALSE, f"{fmt(n - n_fold)} false matches (other folds)"),
         [("SCOPe 2.08", 60, True)]),
        ("Class", (None, None, "not used"),
         [("a\nAll alpha proteins", 38, True), ("b\nAll beta proteins", 60, False),
          ("c to l\n10 more classes", 82, False)]),
        ("Fold", ("o", FOLD, f"{n_fold_other} fold matches"),
         [("a.1\nGlobin-like", 34, True), ("a.2\nLong alpha-hairpin", 56, False),
          ("288 more folds\nin class a", 80, False)]),
        ("Superfamily", ("o", SUPERFAMILY, f"{n_sf_other} superfamily matches"),
         [("a.1.1\nGlobin-like", 38, True), ("a.1.2\nalpha-helical ferredoxin", 68, False)]),
        ("Family", ("o", FAMILY, f"{n_fam} family matches"),
         [("a.1.1.1\nTruncated hemoglobin", 36, True), ("a.1.1.2\nGlobins", 60, False),
          ("a.1.1.0\nautomated matches *", 82, False)]),
        ("Protein", (None, None, "not used"),
         [("Protozoan/bacterial\nhemoglobin", 37, True), ("automated\nmatches *", 64, False)]),
        ("Species", (None, None, "not used"),
         [("Paramecium caudatum\n(ciliate)", 37, True), ("M. tuberculosis,\nHbN", 62, False),
          ("4 more\nspecies", 82, False)]),
        ("Domain", ("*", INK, "the query"),
         [(f"{QUERY}", 37, True), ("d1uvya_, not in\nthe 40% set", 62, False)]),
    ]
    row_y = [61.5 - 7.4 * i for i in range(len(levels))]
    half = 2.4  # half the height of a two-line label, mm
    for i, (name, (mk, col, use), nodes) in enumerate(levels):
        y = row_y[i]
        ax.text(0, y + 1.3, name, fontsize=6, fontweight="bold", va="center")
        if mk == "o":
            ax.plot([0.9], [y - 1.6], ls="", marker="o", ms=3.4, mfc=col, mec="none")
            ax.text(2.4, y - 1.6, use, fontsize=5.2, va="center")
        elif mk == "*":
            ax.plot([0.9], [y - 1.6], ls="", marker="*", ms=5, mfc=col, mec=col)
            ax.text(2.4, y - 1.6, use, fontsize=5.2, va="center")
        else:
            ax.text(0, y - 1.6, use, fontsize=5.2, va="center", color=grey_text)
        for label, x, lineage in nodes:
            ax.text(x, y, label, fontsize=5.4, ha="center", va="center", linespacing=1.05,
                    fontweight="bold" if lineage else "normal", color=INK if lineage else grey_text)
        if name == "Domain":
            ax.plot([30.2], [y], ls="", marker="*", ms=6, mfc=INK, mec=INK)
        if i + 1 < len(levels):
            px = next(x for _, x, lin in nodes if lin)
            for _, cx, _ in levels[i + 1][2]:
                ax.plot([px, cx], [y - half, row_y[i + 1] + half], color=MID, lw=0.5)

    # bands: which levels mean a shared ancestor (SCOPe 2.08 help page)
    def bracket(y_top, y_bot, text):
        x = 99.5
        ax.plot([x, x + 1.2, x + 1.2, x], [y_top, y_top, y_bot, y_bot], color=INK, lw=0.6)
        ax.text(x + 2.2, (y_top + y_bot) / 2, text, fontsize=5.1, va="center", linespacing=1.1)

    bracket(row_y[1] + 2.5, row_y[2] - 2.5, "Grouped by\nstructure only;\nno shared\nancestor implied")
    bracket(row_y[3] + 2.5, row_y[6] - 2.5, "Grouped by\nevidence of a\ncommon\nancestor\n(evolution)")
    ax.text(0, 0.3,
            f"* SCOPe: \"automated matches\" are not true families or proteins. The benchmark still "
            f"counts family codes ending in .0 as families:\n{fmt(n_auto_q)} of the {fmt(nq)} queries are in one. "
            "Level definitions: SCOPe 2.08 help page, scop.berkeley.edu/help/ver=2.08.",
            fontsize=5.0, va="bottom", color="#444444", linespacing=1.15)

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
    print(f"of those, code differs in 2.01: {moved.height}; same superfamily {same_sf.height}; "
          f"superfamily or fold changed {other_sf.height}")
    for r in moved.iter_rows(named=True):
        print(f"  {r['domain_id']}: {r['scop_201']} in 2.01, {r['scop_id']} in 2.08")
    print(f"two-chain domains {len(all_two_chain)}; removed {len(removed)}; rule without them "
          f"{len(q_without)} = foldseek, mmseqs, 3Di_exact, 3Di_sensitive .rocx names")
    print(f"tea_all.rocx and eba.rocx: all {nq_all} queries")
    print("a.102.4.0 family count: foldseek.rocx 3, ours 4")
    print(f"class e: {e_folds.height} folds, each with one superfamily")
    print(f"d3ctaa2: family {ex2['FAMCNT']}, superfamily {ex2['SFAMCNT']}, foldseek.rocx SFAM {ex2['SFAM']}")


if __name__ == "__main__":
    main()
