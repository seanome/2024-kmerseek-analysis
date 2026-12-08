#!/usr/bin/env python3
"""SCOPe40: can two fitted numbers put kmerseek's run E-value on the scale of measured counts?

kmerseek's run E-value (region_run_evalue) comes from theory alone. On SCOPe40 a reported
value of 1 returns 0.12 to 0.99 different-fold hits per query, depending on the alphabet
(PR 232). Its Karlin-Altschul E-value has two numbers fitted when the index is built. This
script asks whether two fitted numbers would be enough for the run E-value too:

    E_fitted = c x E_run ^ b

c and b are fitted on a straight line through the points (ln reported cut-off, ln measured
different-fold hits per query), for the cut-offs of EVALUE_GRID where the measured count is
between FIT_MIN and FIT_MAX per query and rests on at least FIT_MIN_HITS hits. With c = 1 and
b = 1 the value is unchanged.

The fit must not be made on the queries it is checked on. The domains are split at random
into two halves (one split per seed). The different-fold hits of the benchmark queries in one
half give c and b, which are applied to the hits of the queries in the other half, and the
other way round. The fitted values of both halves are then pooled and counted against the
same cut-offs.

What this does not test: kmerseek would fit on shuffled proteins, not on different-fold hits,
and would put b inside the exponent only (on Pr(same)^L, not on the query and database
lengths). The pair tables hold neither the run length nor Pr(same), so only the reported
value can be corrected here.

Usage:
  scope40_run_evalue_fit.py --domains scope_domains.tsv --queries foldseek.rocx \
      --hits hsdm17.k4.c_max.pairs.parquet --name hsdm17.k4.c_max --seeds 1,2,3 --outdir out

Outputs in <outdir>:
  <name>.run_evalue_fit.tsv         seed, fitted_on_second_half, c, b, n_points, n_queries_fit
  <name>.run_evalue_fit_check.tsv   seed, cutoff, before (different-fold hits per query at
                                    reported <= cutoff), after (the same at fitted <= cutoff),
                                    n_fp_before, n_fp_after, n_fp_no_fit, n_queries
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scope40_curves as sc  # noqa: E402
from scope40_merge_measured import TINY, halves  # noqa: E402

FIT_MIN, FIT_MAX, FIT_MIN_HITS = 0.01, 10.0, 10
GRID = np.array(sc.EVALUE_GRID)


def counts_at(scores, n_queries):
    """Hits at or below each cut-off of GRID, and the same per query."""
    n = np.searchsorted(np.sort(scores), GRID, side="right")
    return n, n / n_queries


def fit_line(scores, n_queries):
    """(c, b, number of points) of E_fitted = c x E ^ b from one half's different-fold
    E-values, or None with fewer than three usable cut-offs."""
    n, per_query = counts_at(scores, n_queries)
    use = (per_query >= FIT_MIN) & (per_query <= FIT_MAX) & (n >= FIT_MIN_HITS)
    if use.sum() < 3:
        return None
    b, a = np.polyfit(np.log(GRID[use]), np.log(per_query[use]), 1)
    return float(np.exp(a)), float(b), int(use.sum())


def cross_fit(scores, in_second, n_first, n_second):
    """Fitted values for different-fold E-values `scores`, each from the line of the other
    half. in_second says which half each hit's query is in; n_first and n_second are the
    benchmark queries per half. NaN where the other half gave no line. Also the two lines:
    (fitted_on_second_half, c, b, n_points, n_queries_fit)."""
    scores = np.maximum(np.asarray(scores, dtype=np.float64), TINY)
    out = np.full(len(scores), np.nan)
    lines = []
    for fit_second, n_fit in ((False, n_first), (True, n_second)):
        line = fit_line(scores[in_second == fit_second], n_fit) if n_fit else None
        if line is None:
            lines.append((fit_second, None, None, 0, n_fit))
            continue
        c, b, n_points = line
        apply_to = in_second != fit_second
        out[apply_to] = c * scores[apply_to] ** b
        lines.append((fit_second, c, b, n_points, n_fit))
    return out, lines


def check_rows(seed, scores, fitted, n_queries):
    n_before, before = counts_at(scores, n_queries)
    has = np.isfinite(fitted)
    n_after, after = counts_at(fitted[has], n_queries)
    return pl.DataFrame({"seed": seed, "cutoff": GRID, "before": before, "after": after,
                         "n_fp_before": n_before, "n_fp_after": n_after,
                         "n_fp_no_fit": int((~has).sum()), "n_queries": n_queries})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domains", type=Path, required=True)
    ap.add_argument("--queries", type=Path)
    ap.add_argument("--hits", type=Path, required=True)
    ap.add_argument("--score", default="region_run_evalue")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    dom = sc.domain_table(a.domains)
    codes = sc.query_codes(dom, a.queries)
    h = sc.label(sc.read_hits(a.hits, a.score, [], dom, False, False), dom)
    fp = h.filter(pl.col("q").is_in(codes.to_list()) & (pl.col("label") == 0) & pl.col("score").is_finite())
    del h
    scores, q = fp["score"].to_numpy(), fp["q"].to_numpy()
    code_arr = codes.to_numpy()
    fits, checks = [], []
    for seed in (int(s) for s in a.seeds.split(",")):
        second = halves(dom.height, seed)
        n_second = int(second[code_arr].sum())
        fitted, lines = cross_fit(scores, second[q], len(code_arr) - n_second, n_second)
        fits += [{"seed": seed, "fitted_on_second_half": s, "c": c, "b": b, "n_points": n, "n_queries_fit": nq}
                 for s, c, b, n, nq in lines]
        checks.append(check_rows(seed, scores, fitted, len(code_arr)))
    a.outdir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(fits).write_csv(a.outdir / f"{a.name}.run_evalue_fit.tsv", separator="\t")
    check = pl.concat(checks)
    check.write_csv(a.outdir / f"{a.name}.run_evalue_fit_check.tsv", separator="\t")
    one = check.filter((pl.col("cutoff") - 1.0).abs() < 1e-9)
    print(f"{a.name}: {len(scores)} different-fold hits of {len(code_arr)} queries; at a cut-off of 1, "
          f"before {one['before'][0]:.3f}, after {', '.join(f'{v:.3f}' for v in one['after'])}", file=sys.stderr)


if __name__ == "__main__":
    main()
