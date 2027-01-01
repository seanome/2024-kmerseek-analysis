#!/usr/bin/env python3
"""How many different-fold hits each benchmark query has at or below an E-value cut-off.

scope40_curves.py --evalue-grid reports one number per search: different-fold hits added
up over the benchmark queries, divided by the number of queries. This writes the spread
behind that number: for each score column, how many queries have 0, 1, 2, ... different-fold
hits at or below the cut-off. Queries with no hit at all are counted at 0.

Input: a pairs file of pilot_run_fitted/controls.sbatch (one row per query-target pair,
the smallest value of each score over the pair's regions), read and labelled with
scope40_curves.py's own functions, so the pairs counted are the same.

Output, tab-separated: score, cutoff, n_wrong_hits, n_queries_with_that_many,
n_benchmark_queries.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope40_curves import domain_table, label, query_codes, read_hits  # noqa: E402


def spread(hits: pl.DataFrame, codes: pl.Series, score: str, cutoff: float) -> pl.DataFrame:
    wrong = hits.filter(
        pl.col("q").is_in(codes.to_list())
        & (pl.col("label") == 0)
        & pl.col("score").is_finite()
        & (pl.col("score") <= cutoff)
    )
    per_query = wrong.group_by("q").len().rename({"len": "n_wrong_hits"})
    with_hits = per_query.group_by("n_wrong_hits").len().rename({"len": "n_queries"})
    zero = pl.DataFrame(
        {"n_wrong_hits": [0], "n_queries": [len(codes) - per_query.height]},
        schema=with_hits.schema,
    )
    return (
        pl.concat([zero, with_hits])
        .sort("n_wrong_hits")
        .select(
            pl.lit(score).alias("score"),
            pl.lit(cutoff).alias("cutoff"),
            "n_wrong_hits",
            pl.col("n_queries").alias("n_queries_with_that_many"),
            pl.lit(len(codes)).alias("n_benchmark_queries"),
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--hits", type=Path, required=True)
    ap.add_argument("--columns", default="query,target,run,fitted,midp,fitted_midp")
    ap.add_argument("--scores", default="run,midp,fitted,fitted_midp")
    ap.add_argument("--cutoff", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dom = domain_table(args.domains)
    codes = query_codes(dom, args.queries)
    frames = []
    for score in args.scores.split(","):
        lf = read_hits(args.hits, score, args.columns.split(","), dom, False, False)
        frames.append(spread(label(lf, dom), codes, score, args.cutoff))
    table = pl.concat(frames)
    table.write_csv(args.out, separator="\t")
    totals = table.group_by("score", maintain_order=True).agg(
        (pl.col("n_wrong_hits") * pl.col("n_queries_with_that_many")).sum().alias("n_wrong_pairs")
    )
    print(totals)


if __name__ == "__main__":
    main()
