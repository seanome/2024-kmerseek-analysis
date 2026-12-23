#!/usr/bin/env python3
"""Hit counts, observed/expected ratios, fold-cluster bootstrap and matched-burden sensitivity.

Inputs are the per-setting `*.pairs.parquet` tables written by reduce_regions.py (pair minima
of each score, exact at or below the pair cap) and the SCOPe domain table.

Definitions (docs/figure1d-v7/analysis_plan.md):
  H_sm(t)  ordered query-target pairs whose minimum E_m <= t (inclusive), self pair excluded
  R_sm(t)  H_sm(t) / (N x t), N = every scheduled query (5,713), hits or not
On real queries a false hit is a different-fold target (PR 232); a true relative is a target in
the same family, or in the same superfamily outside the family; fold (same fold, other
superfamily) is reported apart.
"""

from __future__ import annotations

import numpy as np
import polars as pl

SCORE_COLS = {
    ("run", "m"): "run_m", ("step", "m"): "step_m", ("ka", "m"): "ka_m",
    ("run", "o"): "run_o", ("step", "o"): "step_o", ("ka", "o"): "ka_o",
    ("kachain", "o"): "kachain_o", ("mixed", "o"): "mixed_o",
}


def load_domains(path) -> pl.DataFrame:
    d = pl.read_csv(path, separator="\t")
    need = {"domain_id", "scop_class", "scop_fold", "scop_superfamily", "scop_family"}
    missing = need - set(d.columns)
    if missing:
        raise ValueError(f"domain table lacks {sorted(missing)}")
    if d["domain_id"].n_unique() != d.height:
        raise ValueError("domain_id is not unique")
    return d.select(sorted(need))


def classify_pairs(pairs: pl.DataFrame, domains: pl.DataFrame) -> pl.DataFrame:
    """Add `relation`: self, family, superfamily, fold or different_fold (PR 232 levels).

    family: same SCOP family; superfamily: same superfamily, other family; fold: same fold,
    other superfamily; different_fold: anything else. A pair whose query or target is not in
    the domain table raises: labels are never guessed.
    """
    q = domains.select(pl.col("domain_id").alias("query"), pl.col("scop_family").alias("q_fam"),
                       pl.col("scop_superfamily").alias("q_sf"), pl.col("scop_fold").alias("q_fold"))
    t = domains.select(pl.col("domain_id").alias("target"), pl.col("scop_family").alias("t_fam"),
                       pl.col("scop_superfamily").alias("t_sf"), pl.col("scop_fold").alias("t_fold"))
    out = pairs.join(q, on="query", how="left").join(t, on="target", how="left")
    unlabeled = out.filter(pl.col("q_fam").is_null() | pl.col("t_fam").is_null())
    if unlabeled.height:
        r = unlabeled.row(0, named=True)
        raise ValueError(f"no SCOP label for pair {r['query']} -> {r['target']}")
    rel = (pl.when(pl.col("query") == pl.col("target")).then(pl.lit("self"))
           .when(pl.col("q_fam") == pl.col("t_fam")).then(pl.lit("family"))
           .when(pl.col("q_sf") == pl.col("t_sf")).then(pl.lit("superfamily"))
           .when(pl.col("q_fold") == pl.col("t_fold")).then(pl.lit("fold"))
           .otherwise(pl.lit("different_fold")))
    return out.with_columns(rel.alias("relation")).drop(["q_fam", "q_sf", "q_fold", "t_fam", "t_sf", "t_fold"])


def hits_per_query(pairs: pl.DataFrame, queries: list[str], cutoffs_log10: list[float],
                   cols: list[str], keep: pl.Expr | None = None) -> pl.DataFrame:
    """Per query, score column and cut-off: pairs with value <= 10^c (inclusive).

    Every query in `queries` gets a row, with 0 when it has no such pair, so the denominator
    never depends on which queries returned hits. Pairs from queries outside the list raise.
    """
    qset = set(queries)
    if len(qset) != len(queries):
        raise ValueError("query list has duplicates")
    extra = set(pairs["query"].unique().to_list()) - qset
    if extra:
        raise ValueError(f"{len(extra)} pair queries are not in the query list, e.g. {sorted(extra)[0]}")
    p = pairs if keep is None else pairs.filter(keep)
    exprs = [(pl.col(c) <= 10.0 ** x).sum().cast(pl.Int64).alias(f"{c}|{x:+.2f}")
             for c in cols for x in cutoffs_log10]
    wide = p.group_by("query").agg(exprs)
    base = pl.DataFrame({"query": queries})
    wide = base.join(wide, on="query", how="left").fill_null(0)
    long = wide.unpivot(index="query", variable_name="key", value_name="hits")
    return long.select(
        "query",
        pl.col("key").str.split("|").list.get(0).alias("score_col"),
        pl.col("key").str.split("|").list.get(1).cast(pl.Float64).alias("cutoff_log10"),
        "hits",
    )


def ratio(hits: pl.DataFrame, n_queries: int) -> pl.DataFrame:
    """R(t) = sum of hits / (N x t) per score column and cut-off."""
    return (hits.group_by(["score_col", "cutoff_log10"]).agg(pl.col("hits").sum().alias("H"))
            .with_columns((pl.col("H") / (n_queries * 10.0 ** pl.col("cutoff_log10"))).alias("R"),
                          (n_queries * 10.0 ** pl.col("cutoff_log10")).alias("expected"))
            .sort(["score_col", "cutoff_log10"]))


def fold_arrays(hits_by_setting: dict[str, pl.DataFrame], query_fold: dict[str, str],
                score_cols: list[str], cutoffs_log10: list[float]):
    """Sum hits per (cluster, setting, score, cut-off) and queries per cluster.

    Returns (folds, F, n): F has shape (n_folds, n_settings, n_scores, n_cutoffs) and n has the
    number of queries in each fold. The query set must be the same in every setting.
    """
    folds = sorted(set(query_fold.values()))
    fidx = {f: i for i, f in enumerate(folds)}
    settings = list(hits_by_setting)
    F = np.zeros((len(folds), len(settings), len(score_cols), len(cutoffs_log10)), dtype=np.float64)
    qsets = None
    for si, s in enumerate(settings):
        h = hits_by_setting[s]
        qs = frozenset(h["query"].unique().to_list())
        if qsets is None:
            qsets = qs
        elif qs != qsets:
            raise ValueError(f"setting {s} has a different query set")
        h = h.with_columns(pl.col("query").replace_strict(query_fold).alias("fold"))
        agg = h.group_by(["fold", "score_col", "cutoff_log10"]).agg(pl.col("hits").sum())
        for f, c, x, v in agg.iter_rows():
            if c not in score_cols:
                continue
            F[fidx[f], si, score_cols.index(c), _cut_index(cutoffs_log10, x)] = v
    n = np.zeros(len(folds))
    for q in qsets:
        n[fidx[query_fold[q]]] += 1
    return folds, settings, F, n


def _cut_index(cutoffs, x):
    for i, c in enumerate(cutoffs):
        if abs(c - x) < 1e-9:
            return i
    raise KeyError(x)


def ratios_from_arrays(F: np.ndarray, n: np.ndarray, cutoffs_log10, weights: np.ndarray | None = None):
    """R[setting, score, cut-off] (weights: per-fold multiplicities, shape (B, n_folds))."""
    t = 10.0 ** np.asarray(cutoffs_log10)
    if weights is None:
        H = F.sum(axis=0)
        return H / (n.sum() * t)
    H = np.einsum("bf,fsmc->bsmc", weights, F)
    N = weights @ n
    return H / (N[:, None, None, None] * t)


def bootstrap(F, n, cutoffs_log10, draws=1000, seed=20261219):
    """Fold-cluster bootstrap: folds drawn with replacement, all of a fold's queries, settings
    and scores together. Returns R* with shape (draws, settings, scores, cut-offs)."""
    rng = np.random.default_rng(seed)
    nf = F.shape[0]
    idx = rng.integers(0, nf, size=(draws, nf))
    w = np.zeros((draws, nf))
    for b in range(draws):
        w[b] = np.bincount(idx[b], minlength=nf)
    return ratios_from_arrays(F, n, cutoffs_log10, w)


def fold_groups(folds: list[str], k=5, seed=20261219) -> dict[str, int]:
    """Assign each SCOP fold to one of k groups at random (fixed seed)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(folds))
    return {folds[i]: int(j % k) for j, i in enumerate(order)}


def threshold_for_burden(values: np.ndarray, n_queries: int, burden: float, cap: float):
    """Largest cut-off t with (false hits <= t) / n_queries <= burden.

    `values` are the false-hit pair minima (exact up to `cap`). Ties are respected: t is one of
    the observed values (or just below the smallest value when that value alone exceeds the
    burden), so the achieved burden can be below the target. Returns (t, achieved, status) where status is
    "ok", "unreachable" (the smallest value alone exceeds the burden, so t is just below it and
    lets no hit through) or "censored" (the burden is not
    reached below the cap, so the cut-off is the cap).
    """
    allowed = burden * n_queries
    v = np.sort(values[np.isfinite(values)])
    v = v[v <= cap]
    if v.size == 0 or v.size <= allowed:
        return cap, v.size / n_queries, "censored"
    # count(<= t) for each distinct value
    uniq, counts = np.unique(v, return_counts=True)
    cum = np.cumsum(counts)
    ok = np.nonzero(cum <= allowed)[0]
    if ok.size == 0:
        return float(np.nextafter(uniq[0], -np.inf)), 0.0, "unreachable"
    i = ok[-1]
    return float(uniq[i]), float(cum[i]) / n_queries, "ok"
