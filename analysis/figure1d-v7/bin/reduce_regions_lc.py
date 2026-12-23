#!/usr/bin/env python3
"""reduce_regions.py plus region length and low-complexity tables (Figure 1d, spec section 5).

    kmerseek search ... --max-evalue inf | reduce_regions_lc.py --out-prefix OUT/setting \
        --alphabet hp_lehninger2 --rule region --query-fasta q.fa --target-fasta scope40.ids.fa \
        --query-set shuffled --labels-dir data/figure1d-v7/lowcomplexity/labels

Every output of reduce_regions.py is written unchanged, by the same code (this script runs
reduce_regions.Reducer and adds to it). On top, for every region it rebuilds from the two
sequences (scripts/figure1d-v7/lowcomplexity/region_features.py):

  A       positions with the same class symbol on the region's first diagonal (exact, where
          reduce_regions.py's a_proxy is region_length - region_n_mismatches)
  alpha   2 x classes present in both proteins;  B  composition overlap;  w = alpha / (A + alpha)
  p       Pr(same) under the searched rule, checked against kmerseek's region_pr_same
  seg     share of the query span and of the target span masked by SEG; seg_max is the
          more-masked side
  dominant, entropy  share of the most common class symbol, and entropy in bits, of the
          compared positions on each side (low complexity after alphabet reduction)

and writes:

  OUT.lc_bins.parquet     region counts by chained, A/k, L/k, w, span and SEG bin. n_regions is
                          the at-risk denominator (every region kmerseek wrote, except,
                          for shuffled queries, those against the query's own source domain; the
                          search runs with --max-evalue inf); n_pairs and n_queries count pairs and
                          queries with at least one region in the bin. For run, step and ka:
                          regions where the score exists and regions with E <= 0.01, 0.1, 1, 10.
  OUT.lc_pairs.parquet    per pair with run_o, step_o or ka_o <= --pair-cap: for each of the
                          three scores, the value and the region that gives the minimum
                          (A, L, w, B, span, p, SEG on each side, chained).
  OUT.lc_regions_sample.parquet  reduce_regions.py's sampled regions with the columns above.
  OUT.lc_summary.json     Pr(same) rebuild check, pure-Python spot check, rule, db_n_targets.
                          Written last.

Bins: scripts/figure1d-v7/lowcomplexity/bins.py (fixed before any search output was read).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts" / "figure1d-v7" / "lowcomplexity"))
import reduce_regions as rr  # noqa: E402
import bins  # noqa: E402
import kmerseek_pr_same as kps  # noqa: E402
import region_features as rf  # noqa: E402

EXTRA_COLUMNS = {"pr_same_from": pl.Utf8, "db_n_targets": pl.Int64}
CUTS = {"le0.01": 0.01, "le0.1": 0.1, "le1": 1.0, "le10": 10.0}
SCORES = ("run", "step", "ka")
P_TOL = 1e-12
SPOT_EVERY = 5000  # rows per block checked against the pure-Python rebuild


def _bin(col: pl.Expr, edges, labels) -> pl.Expr:
    expr = pl.lit(labels[-1])
    for edge, label in reversed(list(zip(edges, labels[:-1]))):
        expr = pl.when(col < edge).then(pl.lit(label)).otherwise(expr)
    return pl.when(col.is_null() | col.is_nan()).then(pl.lit(bins.MISSING)).otherwise(expr)


def seg_bin(col: pl.Expr) -> pl.Expr:
    return (pl.when(col.is_null()).then(pl.lit(bins.MISSING))
            .when(col == 0).then(pl.lit("0"))
            .when(col < 0.5).then(pl.lit("(0,0.5)"))
            .otherwise(pl.lit(">=0.5")))


def add_bins(df: pl.DataFrame) -> pl.DataFrame:
    k = pl.col("ksize").cast(pl.Float64)
    return df.with_columns(
        (pl.col("region_n_chained").fill_null(1) > 1).alias("chained"),
        _bin(pl.col("A").cast(pl.Float64) / k, bins.LENGTH_EDGES, bins.LENGTH_LABELS).alias("a_over_k"),
        _bin(pl.col("region_run_length").cast(pl.Float64) / k, bins.LENGTH_EDGES, bins.LENGTH_LABELS).alias("l_over_k"),
        _bin(pl.col("w"), bins.W_EDGES, bins.W_LABELS).alias("w_bin"),
        _bin(pl.col("span").cast(pl.Float64), bins.SPAN_EDGES, bins.SPAN_LABELS).alias("span_bin"),
        seg_bin(pl.col("seg_max")).alias("seg_bin"),
    )


BIN_KEYS = ["chained", "a_over_k", "l_over_k", "w_bin", "span_bin", "seg_bin"]
FEATURES = ["A", "region_run_length", "w", "alpha", "B", "span", "region_pr_same", "seg_q", "seg_t",
            "seg_max", "dominant_q", "dominant_t", "dominant_max", "entropy_q", "entropy_t", "region_n_chained", "region_start", "region_end", "target_start", "target_end"]


def lc_bins(df: pl.DataFrame) -> pl.DataFrame:
    aggs = [pl.len().cast(pl.Int64).alias("n_regions"),
            pl.struct("query_name", "target_name").n_unique().cast(pl.Int64).alias("n_pairs"),
            pl.col("query_name").n_unique().cast(pl.Int64).alias("n_queries")]
    for s in SCORES:
        aggs.append(pl.col(s).is_not_null().sum().cast(pl.Int64).alias(f"n_{s}"))
        for name, t in CUTS.items():
            aggs.append((pl.col(s) <= t).sum().cast(pl.Int64).alias(f"n_{s}_{name}"))
    return df.group_by(BIN_KEYS).agg(aggs)


def lc_pairs(df: pl.DataFrame, cap: float) -> pl.DataFrame:
    keys = ["query_name", "target_name"]
    out = None
    for s in SCORES:
        best = (df.filter(pl.col(s).is_not_null())
                .sort([s, "region_start", "target_start"])
                .unique(subset=keys, keep="first", maintain_order=True)
                .select(keys + [pl.col(s).alias(f"{s}_o")] + [pl.col(c).alias(f"{s}_{c}") for c in FEATURES]))
        out = best if out is None else out.join(best, on=keys, how="full", coalesce=True)
    keep = pl.any_horizontal([pl.col(f"{s}_o") <= cap for s in SCORES]).fill_null(False)
    return out.filter(keep).rename({"query_name": "query", "target_name": "target"})


def spot_check(df: pl.DataFrame, qseqs: dict, tseqs: dict, alphabet: str) -> tuple[int, float]:
    """Rows hashed into the sample: rebuild A, w and B with kmerseek_pr_same (pure Python)."""
    h = pl.concat_str(["query_name", "target_name", "region_start", "target_start"], separator="|").hash(seed=7)
    sub = df.filter((h % SPOT_EVERY) == 0)
    worst, n = 0.0, 0
    cache: dict = {}
    for r in sub.iter_rows(named=True):
        key = (r["query_name"], r["target_name"])
        if key not in cache:
            qe = kps.class_sequence(qseqs[key[0]], alphabet)
            te = kps.class_sequence(tseqs[key[1]], alphabet)
            cache[key] = (qe, te, kps.pair_classes(qe, te))
        qe, te, pc = cache[key]
        parts = None if pc is None else kps.region_parts(qe, te, r["region_start"], r["region_end"], r["target_start"], pc)
        n += 1
        if parts is None:
            if r["A"] is not None and r["w"] is not None:
                worst = float("inf")
            continue
        if r["A"] != parts.n_agree:
            worst = float("inf")
            continue
        for got, want in ((r["w"], parts.w), (r["B"], parts.overlap)):
            worst = max(worst, abs(got - want))
    return n, worst


class LcReducer(rr.Reducer):
    def __init__(self, args):
        super().__init__(args)
        self.lc = {"bins": None, "pairs": [], "sample": []}
        self.qseqs = rf.read_fasta(args.query_fasta)
        self.tseqs = rf.read_fasta(args.target_fasta)
        seg_path = Path(args.labels_dir) / "scope40_seg_by_sequence.parquet"
        qseg = rf.load_seg(seg_path, args.query_set)
        tseg = rf.load_seg(seg_path, "real")
        self.qtab = rf.SequenceTable(self.qseqs, args.alphabet, {n: qseg[n] for n in self.qseqs})
        self.ttab = rf.SequenceTable(self.tseqs, args.alphabet, {n: tseg[n] for n in self.tseqs})
        self.check = {"n_rows": 0, "n_p_compared": 0, "n_p_bad": 0, "max_abs_diff_p": 0.0,
                      "n_p_missing_rebuilt": 0, "n_p_missing_kmerseek": 0, "n_a_equals_proxy": 0,
                      "n_spot": 0, "spot_max_abs_diff": 0.0, "rules_seen": set(), "db_n_targets": set()}

    def reduce(self, header: bytes, body: bytes) -> None:
        super().reduce(header, body)
        if not body:
            return
        cols = {**rr.COLUMNS, **EXTRA_COLUMNS}
        df = pl.read_csv(io.BytesIO(header + body), columns=list(cols), schema_overrides=cols,
                         null_values=[""], infer_schema=False)
        df = rr.score_regions(df)
        df = pl.concat([df, rf.region_features(df, self.qtab, self.ttab)], how="horizontal")
        df = df.with_columns((pl.col("region_end") - pl.col("region_start")).alias("span"))
        self._check(df)
        df = add_bins(df)
        # A shuffled query's own source domain is not a chance hit (analysis plan): leave it out of
        # the bins, as the hits tables do (query == target is the source domain).
        b = lc_bins(df.filter(pl.col("query_name") != pl.col("target_name"))
                    if self.args.query_set == "shuffled" else df)
        self.lc["bins"] = b if self.lc["bins"] is None else pl.concat([self.lc["bins"], b]).group_by(BIN_KEYS).agg(pl.all().sum())
        self.lc["pairs"].append(lc_pairs(df, self.args.pair_cap))
        low = pl.any_horizontal([pl.col(s) <= self.args.sample_cap for s in SCORES]).fill_null(False)
        h = pl.concat_str(["query_name", "target_name", "region_start", "target_start"], separator="|").hash(seed=20261219)
        self.lc["sample"].append(
            df.filter(low | ((h % self.args.sample_every) == 0)).select(
                pl.col("query_name").alias("query"), pl.col("target_name").alias("target"), "ksize",
                *FEATURES, "a_proxy", "p_pair", "p_region", "p_region_scaled", "p_length_scaled", "n_classes",
                "run", "step", "ka", "kachain", "region_evalue_source", *BIN_KEYS))

    def _check(self, df: pl.DataFrame) -> None:
        c = self.check
        c["n_rows"] += df.height
        c["rules_seen"].update(df["pr_same_from"].unique().to_list())
        c["db_n_targets"].update(df["db_n_targets"].unique().to_list())
        rule = self.args.rule
        got = df[rf.rebuilt_p(rule)]
        want = df["region_pr_same"]
        both = got.is_not_null() & want.is_not_null()
        diff = (got.filter(both) - want.filter(both)).abs()
        c["n_p_compared"] += int(both.sum())
        c["n_p_bad"] += int((diff > P_TOL).sum())
        c["max_abs_diff_p"] = max(c["max_abs_diff_p"], float(diff.max() or 0.0))
        c["n_p_missing_rebuilt"] += int((got.is_null() & want.is_not_null()).sum())
        c["n_p_missing_kmerseek"] += int((got.is_not_null() & want.is_null()).sum())
        c["n_a_equals_proxy"] += int((df["A"] == df["a_proxy"]).sum())
        n, worst = spot_check(df, self.qseqs, self.tseqs, self.args.alphabet)
        c["n_spot"] += n
        c["spot_max_abs_diff"] = max(c["spot_max_abs_diff"], worst)

    def write(self, out: str, extra: dict) -> None:
        t0 = time.time()
        bins_df = self.lc["bins"].sort(BIN_KEYS) if self.lc["bins"] is not None else pl.DataFrame()
        bins_df.write_parquet(f"{out}.lc_bins.parquet")
        for name, frames in (("pairs", self.lc["pairs"]), ("sample", self.lc["sample"])):
            fname = "lc_pairs" if name == "pairs" else "lc_regions_sample"
            df = pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame({"query": [], "target": []})
            df.write_parquet(f"{out}.{fname}.parquet", compression="zstd")
        super().write(out, extra)
        c = dict(self.check)
        c["rules_seen"] = sorted(c["rules_seen"])
        c["db_n_targets"] = sorted(c["db_n_targets"])
        c["rule_asked"] = self.args.rule
        c["alphabet"] = self.args.alphabet
        c["query_set"] = self.args.query_set
        c["rule_matches"] = c["rules_seen"] == [self.args.rule] or c["n_rows"] == 0
        # rows with nothing to compare (every region_pr_same blank) are a failure, not a pass
        c["p_check_passes"] = (c["n_p_bad"] == 0 and c["n_p_missing_rebuilt"] == 0
                               and (c["n_p_compared"] > 0 or c["n_rows"] == 0))
        c["spot_check_passes"] = c["spot_max_abs_diff"] <= 1e-12
        c["seconds_lc_write"] = round(time.time() - t0, 1)
        Path(f"{out}.lc_summary.json").write_text(json.dumps(c, indent=1) + "\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # reduce_regions.py's own options, same defaults (tests/test_reduce_regions_lc.py checks it)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--input", default="-")
    ap.add_argument("--pair-cap", type=float, default=1000.0)
    ap.add_argument("--sample-cap", type=float, default=10.0)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--block-bytes", type=int, default=256 << 20)
    ap.add_argument("--cutoffs-log10", type=float, nargs="+", default=rr.DEFAULT_CUTOFFS)
    # added here
    ap.add_argument("--alphabet", required=True)
    ap.add_argument("--rule", required=True, choices=rf.RULES)
    ap.add_argument("--query-fasta", required=True)
    ap.add_argument("--target-fasta", required=True)
    ap.add_argument("--query-set", required=True, choices=["real", "shuffled"],
                    help="which SEG labels the queries take (the targets are always real)")
    ap.add_argument("--labels-dir", required=True)
    return ap.parse_args(argv)


def run(stream, args) -> dict:
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    original = rr.Reducer
    rr.Reducer = LcReducer
    try:
        return rr.run(stream, args)
    finally:
        rr.Reducer = original


def main(argv=None):
    args = parse_args(argv)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if args.input == "-":
        run(sys.stdin.buffer, args)
    else:
        with open(args.input, "rb") as fh:
            run(fh, args)
    c = json.loads(Path(f"{args.out_prefix}.lc_summary.json").read_text())
    failed = [k for k in ("rule_matches", "p_check_passes", "spot_check_passes") if not c[k]]
    if failed:  # the tables are written, so they can be looked at, but the job must not count as done
        raise SystemExit(f"reduce_regions_lc.py: {', '.join(failed)} is false; see {args.out_prefix}.lc_summary.json")


if __name__ == "__main__":
    main()
