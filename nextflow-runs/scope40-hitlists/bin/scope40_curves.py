#!/usr/bin/env python3
"""SCOPe40: the two curves of the Foldseek benchmark figure, from one search's full hit list.

1. Per query: true hits ranked above the query's first different-fold hit, at family,
   superfamily and fold level (the rules of bench.noselfhit.awk, as in score_hitlist.py).
2. Precision against recall over all hits of all queries pooled and sorted by score,
   following bench.fdr.noselfhit.awk in github.com/steineggerlab/foldseek-analysis
   (scopbenchmark/scripts, read 2026-12-08):
     - a hit whose query or target is not in the domain list, and the self hit, are skipped;
     - a different-fold hit adds 1 / max(fold size - superfamily size, family size - 1, 1)
       of its query to the false positives, for every query;
     - a true hit counts only for benchmark queries (another member at all three levels) and
       adds 1 / (number of domains the query can find at that level);
     - precision = TP / (TP + FP) per level, recall = TP / number of benchmark queries;
     - one row every 1000 hits and one for the last hit.
   Different from the awk: a pair reported twice keeps its best score (TSV input), and among
   equal scores false positives come first, then query and target order, so the curve does
   not depend on the order a tool wrote ties in.

Everything is done on integer domain codes so that a kmerseek pair table with every pair of
15,177 domains (230 million rows) fits in memory.

Usage:
  scope40_curves.py --domains scope_domains.tsv --hits x.hits.tsv.gz --score bits \
      --higher-first [--fix-names] --name foldseek --outdir curves
  scope40_curves.py --domains scope_domains.tsv --hits x.pairs.parquet --score region_evalue \
      --lower-first --name kmerseek.hsdm17.k4.c_max --outdir curves
--fix-names: Foldseek names a domain by its structure file (d1w2w.1_A); the sequence file
calls the 48 two-chain domains g1w2w.1. Cut to 7 characters and turn the leading d into g
when the sixth character is a dot.

--true-pairs-out: also write <outdir>/<name>.true_pairs.parquet, one row per true hit that
ranks above its query's first different-fold hit, for every query in the domain list (not
only the benchmark queries): query, target, label (family, superfamily or fold).

--query-superfamily <code> (for example c.37.1): a different job. Keep only the hits whose
query is in that superfamily, pool them, sort them by score with the same tie rule as the
precision-recall curve (different-fold hits first among equal scores, then query and target
order), and write only <outdir>/<name>.<code>.counts.tsv: plain running counts, no weights.
Columns n_hits, score, fp (different-fold hits so far), tp_family, tp_superfamily, tp_fold
(true hits so far, by the closest level query and target share). One row every 100 hits,
the last hit, and the last hit before the first different-fold hit (so the count of true
hits ranked above every different-fold hit is exact). Every query of the superfamily
counts, not only the benchmark queries. No row at all when the search has no such hit.

Outputs: <outdir>/<name>.per_query.parquet and <outdir>/<name>.precision_recall.tsv
"""
import argparse
import sys
from pathlib import Path

import polars as pl

LEVELS = ("family", "superfamily", "fold")


def domain_table(path):
    d = pl.read_csv(path, separator="\t").select("domain_id", "scop_id")
    p = pl.col("scop_id").str.split(".")
    d = d.with_columns(p.list.slice(0, 2).list.join(".").alias("fold"),
                       p.list.slice(0, 3).list.join(".").alias("superfamily"),
                       pl.col("scop_id").alias("family"))
    d = d.with_columns(
        (pl.len().over("family") - 1).cast(pl.Int32).alias("famn"),
        (pl.len().over("superfamily") - 1).cast(pl.Int32).alias("sfn"),
        (pl.len().over("fold") - 1).cast(pl.Int32).alias("foldn"),
        pl.col("family").rank("dense").cast(pl.UInt32).alias("fam"),
        pl.col("superfamily").rank("dense").cast(pl.UInt32).alias("sf"),
        pl.col("fold").rank("dense").cast(pl.UInt32).alias("fo"),
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("idx"))
    return d.with_columns(((pl.col("famn") > 0) & (pl.col("sfn") > pl.col("famn"))
                           & (pl.col("foldn") > pl.col("sfn"))).alias("is_query"))


def fix(col):
    c = pl.col(col).str.slice(0, 7)
    return pl.when(c.str.slice(5, 1) == ".").then(pl.lit("g") + c.str.slice(1)).otherwise(c)


def read_hits(path, score, columns, dom, fix_names, higher_first, queries=None):
    """queries: if given, a list of domain ids; only hits with one of them as query are kept."""
    ids = pl.Enum(dom["domain_id"].to_list())
    worst = float("-inf") if higher_first else float("inf")
    if path.suffix == ".parquet":
        lf = pl.scan_parquet(path)
        if queries is not None:
            # on the file's own column, so each block of the file is cut to these rows as it is
            # read and a 10 GB pair table never sits in memory whole
            lf = lf.filter(pl.col("query_domain").cast(pl.Utf8).is_in(queries))
        lf = lf.select(pl.col("query_domain").cast(pl.Utf8).alias("query"),
                                          pl.col("target_domain").cast(pl.Utf8).alias("target"),
                                          pl.col(score).cast(pl.Float64).alias("score"))
        dedup = False  # one row per pair
    else:
        lf = pl.scan_csv(path, separator="\t", has_header=False, new_columns=columns,
                         schema_overrides={score: pl.Float64}).select(
                             "query", "target", pl.col(score).alias("score"))
        dedup = True
    if fix_names:
        lf = lf.with_columns(fix("query").alias("query"), fix("target").alias("target"))
    if queries is not None and path.suffix != ".parquet":
        lf = lf.filter(pl.col("query").is_in(queries))  # after the names are fixed
    lf = (lf.with_columns(pl.col("query").cast(ids, strict=False).to_physical().alias("q"),
                          pl.col("target").cast(ids, strict=False).to_physical().alias("t"),
                          # a pair with no score (no E-value fit) ranks last
                          pl.col("score").fill_nan(None).fill_null(worst))
          .filter(pl.col("q").is_not_null() & pl.col("t").is_not_null() & (pl.col("q") != pl.col("t")))
          .select("q", "t", "score"))
    if dedup:
        lf = lf.group_by("q", "t").agg(pl.col("score").max() if higher_first else pl.col("score").min())
    return lf


def label(lf, dom):
    q = dom.select(pl.col("idx").alias("q"), pl.col("fam").alias("qfam"), pl.col("sf").alias("qsf"),
                   pl.col("fo").alias("qfo"), "famn", "sfn", "foldn", "is_query").lazy()
    t = dom.select(pl.col("idx").alias("t"), pl.col("fam").alias("tfam"), pl.col("sf").alias("tsf"),
                   pl.col("fo").alias("tfo")).lazy()
    return (lf.join(q, on="q").join(t, on="t")
            .with_columns(pl.when(pl.col("tfo") != pl.col("qfo")).then(0)
                          .when(pl.col("tfam") == pl.col("qfam")).then(1)
                          .when(pl.col("tsf") == pl.col("qsf")).then(2).otherwise(3).cast(pl.Int8).alias("label"))
            .select("q", "t", "score", "label", "famn", "sfn", "foldn", "is_query")
            .collect())


def ranked(h, higher_first):
    """Each query's hits in rank order; nfp counts the different-fold hits at or above a row."""
    return (h.select("q", "t", "score", "label")
            .sort(["q", "score", "label", "t"], descending=[False, higher_first, False, False])
            # label 0 (false positive) sorts first among equal scores
            .with_columns((pl.col("label") == 0).cast(pl.Int32).cum_sum().over("q").alias("nfp")))


def true_pairs(s, dom):
    """True hits above each query's first different-fold hit, all queries, ids as strings."""
    ids = pl.Enum(dom["domain_id"].to_list())  # idx is the row number, so code = position
    names = pl.Enum(["fp", *LEVELS])
    return (s.filter(pl.col("nfp") == 0).select("q", "t", "label")
            .select(pl.col("q").cast(ids).cast(pl.Utf8).alias("query"),
                    pl.col("t").cast(ids).cast(pl.Utf8).alias("target"),
                    pl.col("label").cast(pl.UInt32).cast(names).cast(pl.Utf8)))


def per_query(s, dom):
    tp =(s.filter(pl.col("nfp") == 0).group_by("q")
          .agg(*[(pl.col("label") == i + 1).sum().alias(f"tp_{lv}") for i, lv in enumerate(LEVELS)]))
    n = s.group_by("q").agg(pl.len().alias("n_hits"))
    return (dom.filter("is_query").select(pl.col("idx").alias("q"), pl.col("domain_id").alias("query"),
                                          "famn", "sfn", "foldn")
            .join(tp, on="q", how="left").join(n, on="q", how="left").fill_null(0).drop("q"))


def precision_recall(h, dom, higher_first):
    n_queries = dom["is_query"].sum()
    fp_norm = pl.max_horizontal(pl.col("foldn") - pl.col("sfn"), pl.col("famn"), pl.lit(1))
    isq = pl.col("is_query")
    w = (h.sort(["score", "label", "q", "t"], descending=[higher_first, False, False, False])
         .select(
             pl.when(pl.col("label") == 0).then(1 / fp_norm).otherwise(0.0).cum_sum().alias("fp"),
             pl.when((pl.col("label") == 1) & isq).then(1 / pl.col("famn")).otherwise(0.0).cum_sum().alias("tp_family"),
             pl.when((pl.col("label") == 2) & isq).then(1 / (pl.col("sfn") - pl.col("famn"))).otherwise(0.0)
             .cum_sum().alias("tp_superfamily"),
             pl.when((pl.col("label") == 3) & isq).then(1 / (pl.col("foldn") - pl.col("sfn"))).otherwise(0.0)
             .cum_sum().alias("tp_fold"),
             "score")
         .with_row_index("n_hits", offset=1))
    keep = pl.concat([w.gather_every(1000, offset=999), w.tail(1)]).unique("n_hits").sort("n_hits")
    return keep.select(
        "n_hits", "score",
        *[(pl.col(f"tp_{lv}") / (pl.col(f"tp_{lv}") + pl.col("fp"))).alias(f"precision_{lv}") for lv in LEVELS],
        *[(pl.col(f"tp_{lv}") / n_queries).alias(f"recall_{lv}") for lv in LEVELS])


def counts(h, higher_first):
    """Running counts of different-fold and true hits down the pooled, sorted hit list."""
    w = (h.sort(["score", "label", "q", "t"], descending=[higher_first, False, False, False])
         .select("score",
                 (pl.col("label") == 0).cast(pl.Int64).cum_sum().alias("fp"),
                 *[(pl.col("label") == i + 1).cast(pl.Int64).cum_sum().alias(f"tp_{lv}")
                   for i, lv in enumerate(LEVELS)])
         .with_row_index("n_hits", offset=1)
         .select("n_hits", "score", "fp", *[f"tp_{lv}" for lv in LEVELS]))
    keep = pl.concat([w.gather_every(100, offset=99), w.filter(pl.col("fp") == 0).tail(1), w.tail(1)])
    return keep.unique("n_hits").sort("n_hits")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--hits", type=Path, required=True)
    ap.add_argument("--columns", default="query,target,bits,evalue")
    ap.add_argument("--score", required=True)
    d = ap.add_mutually_exclusive_group(required=True)
    d.add_argument("--higher-first", action="store_true")
    d.add_argument("--lower-first", action="store_true")
    ap.add_argument("--fix-names", action="store_true")
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--true-pairs-out", action="store_true",
                    help="also write <name>.true_pairs.parquet (see the top of this file)")
    ap.add_argument("--query-superfamily", metavar="CODE",
                    help="only write <name>.<CODE>.counts.tsv for the queries of this superfamily "
                         "(see the top of this file)")
    a = ap.parse_args()
    dom = domain_table(a.domains)
    if a.query_superfamily:
        sf = a.query_superfamily
        queries = dom.filter(pl.col("superfamily") == sf)["domain_id"].to_list()
        if not queries:
            sys.exit(f"no domain of superfamily {sf} in {a.domains}")
        h = label(read_hits(a.hits, a.score, a.columns.split(","), dom, a.fix_names, a.higher_first,
                            queries), dom)
        a.outdir.mkdir(parents=True, exist_ok=True)
        c = counts(h, a.higher_first)
        c.write_csv(a.outdir / f"{a.name}.{sf}.counts.tsv", separator="\t")
        last = c.tail(1).row(0, named=True) if c.height else dict(fp=0, **{f"tp_{lv}": 0 for lv in LEVELS})
        print(f"{a.name}: {sf}, {h['q'].n_unique()} of {len(queries)} queries have a hit; {h.height} hits: "
              f"{last['fp']} different-fold, {last['tp_family']} same family, "
              f"{last['tp_superfamily']} same superfamily, {last['tp_fold']} same fold", file=sys.stderr)
        return
    h = label(read_hits(a.hits, a.score, a.columns.split(","), dom, a.fix_names, a.higher_first), dom)
    a.outdir.mkdir(parents=True, exist_ok=True)
    s = ranked(h, a.higher_first)
    pq = per_query(s, dom)
    pq.write_parquet(a.outdir / f"{a.name}.per_query.parquet")
    if a.true_pairs_out:
        tp = true_pairs(s, dom)
        tp.write_parquet(a.outdir / f"{a.name}.true_pairs.parquet")
        print(f"{a.name}: {tp.height} true pairs above the first different-fold hit, "
              f"{tp['query'].n_unique()} queries", file=sys.stderr)
    del s
    pr = precision_recall(h, dom, a.higher_first)
    pr.write_csv(a.outdir / f"{a.name}.precision_recall.tsv", separator="\t")
    print(f"{a.name}: {h.height} hits, {pq.height} queries, mean family sensitivity "
          f"{(pq['tp_family'] / pq['famn']).mean():.4f}; last row {pr.tail(1).row(0)}", file=sys.stderr)


if __name__ == "__main__":
    main()
