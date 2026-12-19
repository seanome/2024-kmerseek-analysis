"""SCOPe40: every tool rerun in the hit-list pipeline next to every kmerseek 0.5.0 search.

One number per search and level: per query, the share of true relatives ranked above the
first different-fold hit, averaged over the 5,713 queries of the Foldseek paper's score
file. A query with no hits scores 0.

The other tools use the Foldseek benchmark script's counts of relatives
(sensitivity_foldseek_script: family size - 1; superfamily size - family size + 1; fold
size - superfamily size + 1), the same as the papers' own files. kmerseek's auc_ref_db
divides the superfamily and fold counts by one less (without the + 1), so its superfamily
and fold values are slightly higher than they would be on the tools' scale. Family is the
same for both.

Inputs (--collect; all copied from Sherlock)
  --tools     folder of <tool>.<setting>.real.per_query.parquet from
              /scratch/users/olgabot/scope/results-scope40-hitlists/scored (PR 230).
              Foldseek, Foldseek-TM and 3Di: the 2026-12-06 hit lists rescored with the
              two-chain domain names corrected (fixed.<tool>.per_query.parquet).
  --kmerseek  /scratch/users/olgabot/scope/results-scope40-alphabet-ksize-v050/scope40_v050_auc.tsv
              (PR 229), column auc_ref_db. Extension searches are ranked by region_evalue,
              exact searches by jaccard, as in the Results section (PR 228).
  --paper     data/tea_scope40_rocx_files: the papers' own per-query files, cut to the same
              5,713 queries (tea_all.rocx has 5,737).

Outputs
  tables/scope40_tools_and_kmerseek_settings.tsv   one row per search and level
  figures/scope40_tools_and_kmerseek_settings_by_{family,superfamily}.{svg,png}
      rows sorted from best to worst at that level

Without --collect the figure is redrawn from the table.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_tools_and_kmerseek_settings.tsv"
FIGURE = REPO / "figures" / "scope40_tools_and_kmerseek_settings"
VERSION = "0.5.0"
LEVELS = ["family", "superfamily", "fold"]
# display name, input, per-query file, the paper's own file
TOOLS = [
    ("Foldseek", "structure", "fixed.foldseek.per_query.parquet", "foldseek.rocx"),
    ("Foldseek-TM", "structure", "fixed.foldseek_tm.per_query.parquet", None),
    ("3Di sensitive", "structure", "fixed.3di_sensitive.per_query.parquet", "3Di_sensitive.rocx"),
    ("3Di exact", "structure", "fixed.3di_exact.per_query.parquet", "3Di_exact.rocx"),
    ("TEA sensitive", "sequence", "tea_sensitive.default.real.per_query.parquet", "tea_all.rocx"),
    ("TEA exact", "sequence", "tea_exact.default.real.per_query.parquet", None),
    ("MMseqs2", "sequence", "mmseqs2_seqseq.s7.5.real.per_query.parquet", "mmseqs.rocx"),
]


def read_rocx(path):
    """A paper score file; some are tab-separated and some comma-separated."""
    sep = "," if "," in path.open().readline() else "\t"
    return pl.read_csv(path, separator=sep)


def collect(tools_dir, kmerseek_tsv, paper_dir):
    ref = read_rocx(paper_dir / "foldseek.rocx")["NAME"]
    assert ref.n_unique() == 5713, ref.n_unique()
    rows = []
    for name, kind, fname, rocx in TOOLS:
        d = pl.read_parquet(tools_dir / fname).filter(pl.col("query").is_in(ref.implode()))
        for lv in LEVELS:
            x = d.filter(pl.col("level") == lv)
            assert x.height == 5713, (name, lv, x.height)
            paper = None
            if rocx:
                r = read_rocx(paper_dir / rocx).filter(pl.col("NAME").is_in(ref.implode()))
                assert r.height == 5713, (rocx, r.height)
                paper = r[{"family": "FAM", "superfamily": "SFAM", "fold": "FOLD"}[lv]].mean()
            rows.append(dict(kind="other tool", name=name, input=kind, alphabet=None, ksize=None,
                             setting=None, ranked_by="bit score" if name != "Foldseek-TM" else "TM-score",
                             level=lv, n_queries=5713, sensitivity=x["sensitivity_foldseek_script"].mean(),
                             paper_file=paper))
    k = pl.read_csv(kmerseek_tsv, separator="\t", infer_schema_length=200000)
    k = k.filter(
        (((pl.col("setting") != "exact") & (pl.col("score") == "region_evalue"))
         | ((pl.col("setting") == "exact") & (pl.col("score") == "jaccard")))
        & pl.col("level").is_in(LEVELS)
    )
    assert k.select("alphabet", "ksize", "setting", "level").is_unique().all()
    assert (k["n_queries_ref"] == 5713).all()
    for r in k.sort("alphabet", "ksize", "setting", "level").iter_rows(named=True):
        rows.append(dict(kind=f"kmerseek {VERSION}", name="kmerseek", input="sequence", alphabet=r["alphabet"],
                         ksize=r["ksize"], setting=r["setting"], ranked_by=r["score"], level=r["level"],
                         n_queries=5713, sensitivity=r["auc_ref_db"], paper_file=None))
    out = pl.DataFrame(rows, schema_overrides={"alphabet": pl.Utf8, "ksize": pl.Int64, "setting": pl.Utf8,
                                               "paper_file": pl.Float64})
    out = out.with_columns(pl.col("sensitivity").round(5), pl.col("paper_file").round(5))
    out.write_csv(TABLE, separator="\t")
    return out


def draw(t, sort_level):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pf.use_style()
    # one colour per alphabet size group, smallest alphabets first
    group_colour = [pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")]
    colour = lambda a: group_colour[alphabet_size_group(a)]  # noqa: E731
    km = t.filter(pl.col("kind") == f"kmerseek {VERSION}")
    tools = t.filter(pl.col("kind") == "other tool")
    # rows from best to worst at the level sorted by: a tool by its score, an alphabet by its best search
    tv = dict(tools.filter(pl.col("level") == sort_level).select("name", "sensitivity").iter_rows())
    kv = dict(km.filter(pl.col("level") == sort_level).group_by("alphabet").agg(pl.col("sensitivity").max()).iter_rows())
    order = sorted({**tv, **kv}.items(), key=lambda kv_: (kv_[1], kv_[0]))
    rank = {name: i for i, (name, _) in enumerate(order)}
    pos = {a: rank[a] for a in kv}
    tool_pos = {n: rank[n] for n in tv}
    kinds = {n: kind for n, kind, *_ in TOOLS}

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 150, ncols=3, sharey=True)
    n_search = km.select("alphabet", "ksize", "setting").unique().height
    for ax, lv, letter in zip(axs, LEVELS, "abc"):
        x = km.filter(pl.col("level") == lv)
        ax.scatter(x["sensitivity"], [pos[a] for a in x["alphabet"]], s=5, c=[colour(a) for a in x["alphabet"]],
                   alpha=0.3, linewidths=0, zorder=2)
        best = x.sort("sensitivity", descending=True).group_by("alphabet", maintain_order=True).first()
        ax.scatter(best["sensitivity"], [pos[a] for a in best["alphabet"]], s=14,
                   c=[colour(a) for a in best["alphabet"]], linewidths=0, zorder=3)
        tl = tools.filter(pl.col("level") == lv)
        xmax = max(tl["sensitivity"].max(), tl["paper_file"].max() or 0)
        for r in best.iter_rows(named=True):
            ax.annotate(f"k={r['ksize']}", (r["sensitivity"], pos[r["alphabet"]]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=5, color="black")
        p = tl.filter(pl.col("paper_file").is_not_null())
        ax.scatter(p["paper_file"], [tool_pos[n] for n in p["name"]], s=22, facecolors="none", edgecolors="black",
                   linewidths=0.6, zorder=3)
        ax.scatter(tl["sensitivity"], [tool_pos[n] for n in tl["name"]], s=9, color="black", marker="D",
                   linewidths=0, zorder=4)
        ax.set_xlim(-0.02 * xmax, xmax * 1.08)
        ax.set_xlabel(f"Mean sensitivity up to the first\nfalse positive, {lv} level")
        ax.yaxis.grid(True, color="#e3e3e3", linewidth=0.3, zorder=0)
        ax.set_axisbelow(True)
        pf.panel_label(ax, letter, dx_pt=-4)
    ticks = list(pos.values()) + list(tool_pos.values())
    labels = [f"{a} ({alphabet_size(a)})" for a in pos] + [f"{n} ({kinds[n]})" for n in tool_pos]
    axs[0].set_yticks(ticks, labels)
    axs[0].set_ylim(-0.7, max(tool_pos.values()) + 0.7)
    axs[0].set_ylabel(f"Other tool (input) or kmerseek {VERSION} alphabet (letters),\nbest at {sort_level} level on top")
    axs[LEVELS.index(sort_level)].set_title("rows sorted by this panel", fontsize=6, loc="right")
    handles = [
        Line2D([], [], marker="D", color="black", linestyle="", markersize=3, label="Other tool, rerun here"),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="black", markeredgewidth=0.6,
               linestyle="", markersize=4.5, label="Same tool, the paper's own file"),
        Line2D([], [], marker="o", color=pf.GREY, alpha=0.5, linestyle="", markersize=2.5,
               label=f"One kmerseek search (one alphabet, k and setting; {n_search:,} in all)"),
        Line2D([], [], marker="o", color=pf.GREY, linestyle="", markersize=4,
               label="Best search of that alphabet, with its k"),
    ] + [
        Line2D([], [], marker="s", color=c, linestyle="", markersize=4,
               label=f"kmerseek alphabet with {lo} letters" if lo == hi else f"kmerseek alphabet with {lo} to {hi} letters")
        for c, (lo, hi) in zip(group_colour, ALPHABET_SIZE_GROUPS)
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, FIGURE.with_name(f"{FIGURE.name}_by_{sort_level}"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--tools", type=Path)
    ap.add_argument("--kmerseek", type=Path)
    ap.add_argument("--paper", type=Path, default=REPO / "data" / "tea_scope40_rocx_files")
    a = ap.parse_args()
    t = collect(a.tools, a.kmerseek, a.paper) if a.collect else pl.read_csv(
        TABLE, separator="\t", schema_overrides={"paper_file": pl.Float64, "ksize": pl.Int64})
    for sort_level in ("family", "superfamily"):
        draw(t, sort_level)
    tl = t.filter(pl.col("kind") == "other tool").pivot(on="level", index="name", values="sensitivity")
    print(tl)
    km = t.filter(pl.col("kind") == f"kmerseek {VERSION}")
    for lv in LEVELS:
        print(lv, km.filter(pl.col("level") == lv).sort("sensitivity", descending=True)
              .select("alphabet", "ksize", "setting", "sensitivity").head(3).rows())


if __name__ == "__main__":
    main()
