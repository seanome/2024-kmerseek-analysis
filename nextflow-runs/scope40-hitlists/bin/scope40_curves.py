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

3. With --fp-per-query: relatives found against different-fold hits per query. The hits of
   the benchmark queries (or of those listed in --queries) are pooled and sorted by score,
   false positives first among equal scores. Row n_fp = c is the list cut just before its
   (c + 1)-th different-fold hit: fp_per_query = c / number of queries, and sensitivity_<level>
   is the mean over queries of the share of a query's relatives in the list so far (the
   weights of curve 2: 1 / family size, 1 / (superfamily - family), 1 / (fold - superfamily)).
   A different-fold hit is a known wrong answer, so fp_per_query is an E-value measured on
   the benchmark: wrong hits per query at that score cut-off. Rows are kept for about 400
   values of c spaced by ratio, for c = 0, for the last c, and for 0.01, 0.1, 1 and 10 false
   positives per query (the last c when the list has fewer).
4. With --evalue-grid (a score that is an E-value, --lower-first): for cut-offs from 1e-12
   to 1e4, four per factor of 10, the number of different-fold hits of those queries with a
   score at or below the cut-off, per query. Equal to the cut-off if the E-value is right.
   With --fp-rule different-superfamily, 3 and 4 count a hit in another superfamily as false
   (Edgar's rule for a false hit, drive5.com/reseek/scop40.html): a same-fold hit in another
   superfamily is then false, sorts first among equal scores, and sensitivity_fold is empty.
   Curves 1 and 2 do not change.

Outputs: <outdir>/<name>.per_query.parquet and <outdir>/<name>.precision_recall.tsv; with
--fp-per-query <outdir>/<name>.fp_per_query.tsv; with --evalue-grid
<outdir>/<name>.evalue_check.tsv. --only-new writes only the last two.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

LEVELS = ("family", "superfamily", "fold")
FP_PER_QUERY_AT = (0.01, 0.1, 1.0, 10.0)
EVALUE_GRID = [10.0 ** (i / 4) for i in range(-48, 17)]  # 1e-12 to 1e4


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


def read_hits(path, score, columns, dom, fix_names, higher_first):
    ids = pl.Enum(dom["domain_id"].to_list())
    worst = float("-inf") if higher_first else float("inf")
    if path.suffix == ".parquet":
        lf = pl.scan_parquet(path).select(pl.col("query_domain").cast(pl.Utf8).alias("query"),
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


def query_codes(dom, queries_file=None):
    """Codes of the queries the pooled curves count: the benchmark queries, or those of them
    whose name is in the first column of queries_file (a header line matches no domain)."""
    q = dom.filter("is_query")
    if queries_file is not None:
        names = {line.split()[0] for line in queries_file.read_text().splitlines() if line.strip()}
        q = q.filter(pl.col("domain_id").is_in(list(names)))
    return q["idx"]


def is_false(rule):
    """True for a hit that counts as a false positive under --fp-rule: a different fold
    (label 0) by default; with different-superfamily, also a same-fold hit in another
    superfamily (label 3)."""
    if rule == "different-fold":
        return pl.col("label") == 0
    if rule == "different-superfamily":
        return pl.col("label").is_in([0, 3])
    raise ValueError(f"unknown --fp-rule {rule!r}")


def fp_per_query(h, dom, higher_first, codes, rule="different-fold"):
    """Curve 3 of the top of this file, one row per kept count of false positives (rule:
    see is_false). With different-superfamily, sensitivity_fold is written empty."""
    n_queries = len(codes)
    false = is_false(rule)
    w = (h.filter(pl.col("q").is_in(codes.to_list()))
         # false positives first among equal scores: their sort key is 0, a true hit's is its
         # label (1-3). Under the default rule this key equals the label itself.
         .with_columns(pl.when(false).then(0).otherwise(pl.col("label")).cast(pl.Int8).alias("fp_first"))
         .sort(["score", "fp_first", "q", "t"], descending=[higher_first, False, False, False])
         .select(
             false.cast(pl.Int64).cum_sum().alias("n_fp"),
             (pl.when(pl.col("label") == 1).then(1 / pl.col("famn")).otherwise(0.0)).cum_sum().alias("tp_family"),
             (pl.when(pl.col("label") == 2).then(1 / (pl.col("sfn") - pl.col("famn"))).otherwise(0.0))
             .cum_sum().alias("tp_superfamily"),
             (pl.when(pl.col("label") == 3).then(1 / (pl.col("foldn") - pl.col("sfn"))).otherwise(0.0))
             .cum_sum().alias("tp_fold"),
             "score"))
    last = int(w["n_fp"][-1]) if w.height else 0
    keep = {0, last, *(min(int(x * n_queries), last) for x in FP_PER_QUERY_AT)}
    if last > 1:
        keep |= {int(round(v)) for v in np.geomspace(1, last, 400)}
    rows = (w.filter(pl.col("n_fp").is_in(sorted(keep))).group_by("n_fp", maintain_order=True)
            .agg(pl.col("score").last(), *[pl.col(f"tp_{lv}").last() for lv in LEVELS]))
    grid = pl.DataFrame({"n_fp": sorted(keep)}, schema={"n_fp": pl.Int64})
    # no row for n_fp = 0 when the best-scoring hit of all is a false positive
    out = (grid.join(rows, on="n_fp", how="left").sort("n_fp")
           .with_columns(*[pl.col(f"tp_{lv}").fill_null(0.0) for lv in LEVELS])
           .select("n_fp", (pl.col("n_fp") / n_queries).alias("fp_per_query"),
                   pl.col("score").alias("worst_score_in_list"),
                   *[(pl.col(f"tp_{lv}") / n_queries).alias(f"sensitivity_{lv}") for lv in LEVELS],
                   pl.lit(n_queries).alias("n_queries")))
    if rule == "different-superfamily":
        # a fold hit is a false positive here, so there is no fold-level sensitivity
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("sensitivity_fold"))
    return out


def evalue_check(h, codes, rule="different-fold"):
    """Curve 4: false positives per query (rule: see is_false) at or below each reported
    E-value cut-off."""
    n_queries = len(codes)
    hq = h.filter(pl.col("q").is_in(codes.to_list()) & pl.col("score").is_finite())
    fp = np.sort(hq.filter(is_false(rule))["score"].to_numpy())
    n_fp = np.searchsorted(fp, EVALUE_GRID, side="right")
    return pl.DataFrame({"reported_evalue": EVALUE_GRID, "n_fp": n_fp,
                         "measured_fp_per_query": n_fp / n_queries,
                         "n_hits_with_score": hq.height, "n_queries": n_queries})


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
    ap.add_argument("--fp-per-query", action="store_true", help="also write <name>.fp_per_query.tsv")
    ap.add_argument("--evalue-grid", action="store_true", help="also write <name>.evalue_check.tsv")
    ap.add_argument("--queries", type=Path, help="count only the benchmark queries named in "
                    "this file's first column (for --fp-per-query and --evalue-grid)")
    ap.add_argument("--only-new", action="store_true",
                    help="write only the --fp-per-query and --evalue-grid files")
    ap.add_argument("--fp-rule", choices=["different-fold", "different-superfamily"], default="different-fold",
                    help="which hit counts as false in the --fp-per-query and --evalue-grid files: one in "
                    "another fold (default), or one in another superfamily (Edgar's rule, "
                    "drive5.com/reseek/scop40.html); with different-superfamily, sensitivity_fold is "
                    "written empty. Output file names do not change.")
    a = ap.parse_args()
    if a.evalue_grid and a.higher_first:
        ap.error("--evalue-grid needs a score that is an E-value (--lower-first)")
    dom = domain_table(a.domains)
    h = label(read_hits(a.hits, a.score, a.columns.split(","), dom, a.fix_names, a.higher_first), dom)
    a.outdir.mkdir(parents=True, exist_ok=True)
    codes = query_codes(dom, a.queries)
    if a.fp_per_query:
        fq = fp_per_query(h, dom, a.higher_first, codes, a.fp_rule)
        fq.write_csv(a.outdir / f"{a.name}.fp_per_query.tsv", separator="\t")
        print(f"{a.name}: {len(codes)} queries, {fq['n_fp'][-1]} {a.fp_rule} hits, family "
              f"sensitivity {fq['sensitivity_family'][-1]:.4f} over the whole list", file=sys.stderr)
    if a.evalue_grid:
        evalue_check(h, codes, a.fp_rule).write_csv(a.outdir / f"{a.name}.evalue_check.tsv", separator="\t")
    if a.only_new:
        return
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
