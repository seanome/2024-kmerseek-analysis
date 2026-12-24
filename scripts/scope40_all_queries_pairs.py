"""SCOPe40: every search scored over all 15,177 queries, next to the benchmark's 5,737.

Every tool was run with all 15,177 SCOPe40 domains as queries. The Foldseek benchmark
scores only the 5,737 queries that have at least one other domain in their family, one in
their superfamily outside the family, and one in their fold outside the superfamily. This
script scores each search both ways, to show whether that cut changes the picture.

A pair is a query and a target in the same family, the same superfamily but not the same
family, or the same fold but not the same superfamily. A search "finds" it when it ranks
the target above the query's first different-fold hit.

Per search, level and query set:
  pairs_possible   family: other domains in the query's family; superfamily: other domains
                   in its superfamily outside its family; fold: other domains in its fold
                   outside its superfamily. Summed over the queries of the set.
  pairs_found      true pairs of that level above the query's first different-fold hit,
                   summed over the queries of the set.
  percent_pairs_found          100 * pairs_found / pairs_possible. A few very large
                               families hold most of the pairs, so they set this number.
  mean_per_query_sensitivity   per query with at least one pair possible at that level,
                               found / possible; then the mean over those queries. A query
                               with no hits scores 0. This is what the figure shows.

Inputs (--collect, a folder copied from Sherlock
/scratch/users/olgabot/scope/results-scope40-hitlists)
  kmerseek/kmerseek.<alphabet>.k<k>.<setting>.hits_to_first_fp.parquet  (16 searches)
  scored/{tea_sensitive,tea_exact}.default.real..., mmseqs2_seqseq.s7.5.real...
  --structure  folder of fixed.<tool>.hits_to_first_fp.parquet: the 2026-12-06 structure hit
               lists rescored with the two-chain domain names corrected
  --domains    table of domain_id and scop_id (a.1.1.1) for the 15,177 SCOPe40 domains
  --check      optional folder of <tool>.per_query.parquet (benchmark queries only, columns
               tp_family, tp_superfamily, tp_fold): pairs_found must equal their sums

Outputs
  tables/scope40_all_queries_pairs.tsv
  figures/scope40_all_queries_pairs.{svg,png}

Without --collect the figure is redrawn from the table.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "nextflow-runs" / "scope40-hitlists" / "bin"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_all_queries_pairs.tsv"
FIGURE = REPO / "figures" / "scope40_all_queries_pairs"
LEVELS = ["family", "superfamily", "fold"]
ALL = "all 15,177 queries"
BENCHMARK = "5,737 benchmark queries"
# display name, input, hit file, per-query file used by --check
STRUCTURE_TOOLS = [
    ("Foldseek", "structure", "fixed.foldseek", "foldseek"),
    ("Foldseek-TM", "structure", "fixed.foldseek_tm", None),
    ("3Di sensitive", "structure", "fixed.3di_sensitive", None),
    ("3Di exact", "structure", "fixed.3di_exact", None),
]
SEQUENCE_TOOLS = [
    ("TEA sensitive", "sequence", "tea_sensitive.default.real", "tea_sensitive"),
    ("TEA exact", "sequence", "tea_exact.default.real", None),
    ("MMseqs2", "sequence", "mmseqs2_seqseq.s7.5.real", "mmseqs2"),
]


def possible_pairs(domains):
    """One row per query and level: how many true pairs there are to find."""
    from scope40_curves import domain_table

    d = domain_table(domains)
    assert d.height == 15177 and d["is_query"].sum() == 5737, (d.height, d["is_query"].sum())
    d = d.select(pl.col("domain_id").alias("query"), "is_query", "family",
                 pl.col("famn").alias("n_family"),
                 (pl.col("sfn") - pl.col("famn")).alias("n_superfamily"),
                 (pl.col("foldn") - pl.col("sfn")).alias("n_fold"))
    # check: summed over all queries, the family count is sum over families of n * (n - 1)
    sizes = d.group_by("family").len()["len"]
    by_family = int((sizes * (sizes - 1)).sum())
    print(f"pairs possible, family level, all queries: {d['n_family'].sum():,}; "
          f"sum over families of n*(n-1): {by_family:,}")
    assert d["n_family"].sum() == by_family
    return d.drop("family").unpivot(index=["query", "is_query"], variable_name="level",
                                    value_name="possible").with_columns(
                                        pl.col("level").str.strip_prefix("n_"))


def score(path, possible):
    """Rows of the table for one search: each level, for all queries and the benchmark's."""
    found = (pl.read_parquet(path).filter(pl.col("label").is_in(LEVELS))
             .select("query", "target", pl.col("label").alias("level")).unique(["query", "target"]))
    assert (found["query"] != found["target"]).all(), path
    assert found["query"].is_in(possible["query"].implode()).all(), path
    per_query = possible.join(found.group_by("query", "level").len("found"), on=["query", "level"],
                              how="left").with_columns(pl.col("found").fill_null(0))
    assert (per_query["found"] <= per_query["possible"]).all(), path
    rows = []
    for query_set, d in ((ALL, per_query), (BENCHMARK, per_query.filter(pl.col("is_query")))):
        for lv in LEVELS:
            x = d.filter((pl.col("level") == lv) & (pl.col("possible") > 0))
            rows.append(dict(level=lv, query_set=query_set, n_queries_with_pairs=x.height,
                             pairs_possible=x["possible"].sum(), pairs_found=x["found"].sum(),
                             percent_pairs_found=100 * x["found"].sum() / x["possible"].sum(),
                             mean_per_query_sensitivity=(x["found"] / x["possible"]).mean()))
    return rows


def collect(folder, structure, domains, check):
    possible = possible_pairs(domains)
    searches = [(name, "other tool", kind, None, structure / f"{stem}.hits_to_first_fp.parquet", chk)
                for name, kind, stem, chk in STRUCTURE_TOOLS]
    searches += [(name, "other tool", kind, None, folder / "scored" / f"{stem}.hits_to_first_fp.parquet", chk)
                 for name, kind, stem, chk in SEQUENCE_TOOLS]
    files = sorted((folder / "kmerseek").glob("kmerseek.*.hits_to_first_fp.parquet"))
    assert len(files) == 16, len(files)
    for f in files:
        alphabet, k, setting = f.name.removeprefix("kmerseek.").removesuffix(".hits_to_first_fp.parquet").split(".")
        searches.append((f"{alphabet}, {k.replace('k', 'k=')}, {setting}", "kmerseek 0.4.0", "sequence",
                         alphabet, f, None))
    rows = []
    for name, kind, input_, alphabet, path, chk in searches:
        scored = score(path, possible)
        rows += [dict(name=name, kind=kind, input=input_, alphabet=alphabet, **r) for r in scored]
        if check and chk:
            ref = pl.read_parquet(check / f"{chk}.per_query.parquet")
            for r in scored:
                if r["query_set"] == BENCHMARK:
                    want = int(ref[f"tp_{r['level']}"].sum())
                    print(f"check {name}, {r['level']}, {BENCHMARK}: pairs_found {r['pairs_found']:,}; "
                          f"{chk}.per_query.parquet {want:,}")
                    assert r["pairs_found"] == want, (name, r["level"], r["pairs_found"], want)
    out = pl.DataFrame(rows, schema_overrides={"alphabet": pl.Utf8}).with_columns(
        pl.col("percent_pairs_found").round(3), pl.col("mean_per_query_sensitivity").round(5))
    out.write_csv(TABLE, separator="\t")
    return out


def draw(t):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pf.use_style()
    group_colour = [pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")]
    t = t.with_columns(
        pl.when(pl.col("kind") == "other tool").then(pl.col("name") + " (" + pl.col("input") + ")")
        .otherwise(pl.col("name")).alias("row"),
        (100 * pl.col("mean_per_query_sensitivity")).alias("x"))
    colour = {r["row"]: "black" if r["kind"] == "other tool" else group_colour[alphabet_size_group(r["alphabet"])]
              for r in t.iter_rows(named=True)}
    order = (t.filter((pl.col("level") == "superfamily") & (pl.col("query_set") == ALL))
             .sort("x", "row")["row"].to_list())
    pos = {s: i for i, s in enumerate(order)}
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 95, ncols=3, sharey=True)
    for ax, lv, letter in zip(axs, LEVELS, "abc"):
        x = t.filter(pl.col("level") == lv)
        # the open mark is the larger one, so its ring shows when the two values are the same
        d = x.filter(pl.col("query_set") == BENCHMARK)
        ax.scatter(d["x"], [pos[s] for s in d["row"]], s=24, facecolors="none",
                   edgecolors=[colour[s] for s in d["row"]], linewidths=0.6, zorder=3, clip_on=False)
        d = x.filter(pl.col("query_set") == ALL)
        ax.scatter(d["x"], [pos[s] for s in d["row"]], s=7, c=[colour[s] for s in d["row"]],
                   linewidths=0, zorder=4, clip_on=False)
        ax.set_xlim(0, x["x"].max() * 1.08)
        ax.set_xlabel(f"Mean share of a query's true pairs found\nabove its first false positive,\n{lv} level (%)")
        ax.yaxis.grid(True, color="#e3e3e3", linewidth=0.3, zorder=0)
        ax.set_axisbelow(True)
        pf.panel_label(ax, letter, dx_pt=-4)
    axs[0].set_yticks(list(pos.values()), list(pos))
    axs[0].set_ylim(-0.7, len(pos) - 0.3)
    axs[0].set_ylabel("Other tool (input) or kmerseek 0.4.0 search (alphabet, k, setting),\n"
                      "best at superfamily level over all queries on top")
    handles = [
        Line2D([], [], marker="o", color=pf.GREY, linestyle="", markersize=3, label="All 15,177 queries"),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=pf.GREY, markeredgewidth=0.6,
               linestyle="", markersize=5, label="The benchmark's 5,737 queries"),
        Line2D([], [], marker="s", color="black", linestyle="", markersize=4, label="Other tool"),
    ] + [Line2D([], [], marker="s", color=c, linestyle="", markersize=4,
                label=f"kmerseek 0.4.0, {lo} letters" if lo == hi else f"kmerseek 0.4.0, {lo} to {hi} letters")
         for c, (lo, hi) in zip(group_colour, ALPHABET_SIZE_GROUPS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", type=Path)
    ap.add_argument("--structure", type=Path)
    ap.add_argument("--domains", type=Path)
    ap.add_argument("--check", type=Path)
    a = ap.parse_args()
    t = (collect(a.collect, a.structure, a.domains, a.check) if a.collect
         else pl.read_csv(TABLE, separator="\t", schema_overrides={"alphabet": pl.Utf8}))
    draw(t)
    with pl.Config(tbl_rows=60, tbl_cols=12, tbl_width_chars=220, fmt_str_lengths=40):
        print(t.filter(pl.col("level") == "superfamily").drop("level", "alphabet")
              .sort("query_set", "mean_per_query_sensitivity", descending=[False, True]))


if __name__ == "__main__":
    main()
