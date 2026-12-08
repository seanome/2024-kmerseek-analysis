#!/usr/bin/env python3
"""SCOPe40: merge several kmerseek searches into one hit list, two ways, and score both.

A query-target pair found by more than one search needs one score. Two rules:

reported  The pair takes its smallest reported E-value over the searches. This trusts each
          search's E-value to mean the same thing, which is what is in doubt.
measured  Each search's E-value is first replaced by a count made on the benchmark: the
          number of different-fold hits per query with an E-value at or below it. The pair
          takes its smallest count over the searches. Searches are then compared by how many
          wrong hits each lets in, not by what each reports.

The count must not be made on the queries it is used for, or the labels being scored would
set the scores. So the 15,177 domains are split at random into two halves (--seeds, one
split per seed). The hits of a query in one half are given counts from the different-fold
hits of the queries in the other half, divided by the number of domains in that half.

Between two neighbouring different-fold E-values of the other half the count is read off
the straight line between them, on a log10 E-value axis, so two hits of one search never
tie unless their E-values do. Below the smallest different-fold E-value e0 of the other
half the count is E / e0 (less than one hit in that half). A pair with no E-value is left
out of both merged lists.

Scored as in scope40_curves.py: per query, relatives ranked above the first different-fold
hit; and relatives found against different-fold hits per query, pooled.

Usage:
  scope40_merge_measured.py --domains scope_domains.tsv --queries foldseek.rocx \
      --search hsdm17.k4.c_max=/path/hsdm17.k4.c_max.pairs.parquet --search ... \
      --score region_evalue --seeds 1,2,3 --outdir merged

Outputs in <outdir>:
  merge_summary.tsv            list, level, mean sensitivity up to the first false positive
                               on both scales (see README: LoL-align's and Foldseek's
                               denominators), number of queries
  <list>.per_query.parquet     list = merged_reported, merged_measured_seed<N>, single.<name>
  <list>.fp_per_query.tsv      the pooled curve of each merged list
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scope40_curves as sc  # noqa: E402

TINY = 1e-300  # an E-value of 0 (underflow) is moved here so its log exists


def measured_count(e, fp_sorted):
    """Different-fold hits at or below each E-value in e, read off fp_sorted (ascending
    E-values of the other half's different-fold hits), with the straight-line rule of the
    top of this file. Never decreases as e grows."""
    e = np.maximum(np.asarray(e, dtype=np.float64), TINY)
    n = len(fp_sorted)
    if n == 0:
        return np.zeros(len(e))
    fp = np.maximum(fp_sorted, TINY)
    i = np.searchsorted(fp, e, side="right")
    lo = np.log10(fp[np.clip(i - 1, 0, n - 1)])
    hi = np.log10(fp[np.clip(i, 0, n - 1)])
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(hi > lo, (np.log10(e) - lo) / (hi - lo), 0.0)
    out = i + np.clip(frac, 0.0, 1.0)
    out = np.where(i == 0, e / fp[0], out)
    return np.where(i >= n, float(n), out)


def halves(n_domains, seed):
    """True for the domains of the second half of one random split."""
    return np.random.default_rng(seed).permutation(n_domains) < n_domains // 2


def add_measured(h, codes, seeds, n_domains):
    """The scored queries' hits of one search with a measured_seed<N> column per split of
    the n_domains domains (domains with no hit are in a half too)."""
    fin = h.filter(pl.col("score").is_finite())
    fp = fin.filter(pl.col("label") == 0).select("q", "score")
    fp_q, fp_score = fp["q"].to_numpy(), fp["score"].to_numpy()
    hq = fin.filter(pl.col("q").is_in(codes.to_list())).select("q", "t", "label", pl.col("score").alias("reported"))
    q, e = hq["q"].to_numpy(), hq["reported"].to_numpy()
    cols = []
    for seed in seeds:
        second = halves(n_domains, seed)
        m = np.empty(len(e))
        for own in (False, True):
            other = np.sort(fp_score[second[fp_q] != own])
            n_other = int((second != own).sum())
            mine = second[q] == own
            m[mine] = measured_count(e[mine], other) / n_other
        cols.append(pl.Series(f"measured_seed{seed}", m))
    return hq.with_columns(cols)


def score_list(pairs, score_col, dom, codes):
    """Per-query table and pooled curve of one list ranked by score_col, smaller first."""
    attrs = dom.select(pl.col("idx").alias("q"), "famn", "sfn", "foldn", "is_query")
    h = pairs.select("q", "t", pl.col(score_col).alias("score"), "label").join(attrs, on="q")
    pq = sc.per_query(sc.ranked(h, False), dom)
    names = dom.filter(pl.col("idx").is_in(codes.to_list()))["domain_id"]
    return pq.filter(pl.col("query").is_in(names.to_list())), sc.fp_per_query(h, dom, False, codes)


def summary_rows(name, pq):
    lol = {"family": pl.col("famn"), "superfamily": pl.col("sfn") - pl.col("famn"),
           "fold": pl.col("foldn") - pl.col("sfn")}
    fs = {"family": pl.col("famn"), "superfamily": pl.col("sfn") + 1 - pl.col("famn"),
          "fold": pl.col("foldn") + 1 - pl.col("sfn")}
    return [{"list": name, "level": lv,
             "mean_sensitivity": pq.select((pl.col(f"tp_{lv}") / lol[lv]).mean()).item(),
             "mean_sensitivity_foldseek_script": pq.select((pl.col(f"tp_{lv}") / fs[lv]).mean()).item(),
             "n_queries": pq.height} for lv in sc.LEVELS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--queries", type=Path)
    ap.add_argument("--search", action="append", required=True, metavar="NAME=PAIRS.parquet")
    ap.add_argument("--score", default="region_evalue")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    dom = sc.domain_table(a.domains)
    codes = sc.query_codes(dom, a.queries)
    a.outdir.mkdir(parents=True, exist_ok=True)
    rows, parts = [], []
    for item in a.search:
        name, _, path = item.partition("=")
        h = sc.label(sc.read_hits(Path(path), a.score, [], dom, False, False), dom)
        single = add_measured(h, codes, seeds, dom.height)
        del h
        pq, _ = score_list(single, "reported", dom, codes)
        pq.write_parquet(a.outdir / f"single.{name}.per_query.parquet")
        rows += summary_rows(f"single.{name}", pq)
        print(f"{name}: {single.height} scored pairs of {len(codes)} queries, family "
              f"{rows[-3]['mean_sensitivity']:.4f}", file=sys.stderr)
        parts.append(single)
    measured = [f"measured_seed{s}" for s in seeds]
    merged = (pl.concat(parts).group_by("q", "t")
              .agg(pl.col("label").first(), pl.col("reported").min(), *[pl.col(c).min() for c in measured]))
    del parts
    for col, name in [("reported", "merged_reported"), *[(c, f"merged_{c}") for c in measured]]:
        pq, curve = score_list(merged, col, dom, codes)
        pq.write_parquet(a.outdir / f"{name}.per_query.parquet")
        curve.write_csv(a.outdir / f"{name}.fp_per_query.tsv", separator="\t")
        rows += summary_rows(name, pq)
        print(f"{name}: {merged.height} pairs, family {rows[-3]['mean_sensitivity']:.4f}", file=sys.stderr)
    pl.DataFrame(rows).write_csv(a.outdir / "merge_summary.tsv", separator="\t")


if __name__ == "__main__":
    main()
