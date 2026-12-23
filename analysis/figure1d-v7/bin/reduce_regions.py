#!/usr/bin/env python3
"""Reduce kmerseek 0.6.0 search output (one CSV row per region) to compact tables, streaming.

    kmerseek search ... --max-evalue inf | reduce_regions.py --out-prefix OUT/setting

kmerseek writes every region of one query before the next query (main.rs writes each batch's
results in query order), so the stream is read in blocks that always end at a query boundary
and every query is reduced exactly once. A query seen in two blocks stops the run.

Three E-values per region (docs/figure1d-v7/audit-kmerseek-060.md, sections 3 and 4):

  run   raw run E-value, `region_run_evalue`, never step-adjusted by kmerseek
  step  run E-value x f(p), f(p) = (1-p)/(-ln p), p = that region's `region_pr_same`;
        f = 1 when 1-p < 1e-12 (evalue.rs:624-631). Checked against `region_evalue` on
        `run_step` rows, where kmerseek wrote exactly this product.
  ka    `region_ka_evalue` of a single region (`region_n_chained == 1`). A chain's
        `region_ka_evalue` is a sum P-value times the number of targets, a different
        statistic, so it is kept apart as `kachain` and never used as KA.

`region_evalue` is a mixed score (KA when present, else step); it is carried as `mixed` for
reference only.

A region is *matched* when run, step and ka are all present. Per ordered query-target pair:
  *_m  minimum over matched regions (null when the pair has none)
  *_o  minimum over every region where that score is present ("operational")
Each minimum is taken on its own, so the region giving the run minimum can differ from the one
giving the KA minimum.

Outputs (OUT = --out-prefix):
  OUT.pairs.parquet       pairs where any minimum is <= --pair-cap (default 1000). A value
                          above the cap is still exact or larger than the cap; values at or
                          below the cap are exact. Columns: query, target, run_m, step_m, ka_m,
                          run_o, step_o, ka_o, kachain_o, mixed_o, n_regions, n_matched.
  OUT.queries.parquet     one row per query that wrote any region: region and pair counts by
                          what was scoreable (coverage). Queries with no row are added
                          downstream from the fixed query list, never inferred here.
  OUT.region_counts.parquet  per query, score (run, step, ka, kachain) and set (m, o): regions
                          with E <= t at each cut-off of --cutoffs-log10.
  OUT.region_bins.parquet per setting: region counts by source, chain, A/k, L/k, span and p
                          bins, with counts at E <= 0.01, 1 and 10 for each score.
  OUT.regions_sample.parquet  every region with run, step or ka <= --sample-cap (default 10),
                          plus a 1-in---sample-every sample of the rest (by polars' hash: the same rows
                          every time in one polars version, other rows in another), with
                          coordinates, L, A-proxy, p and the scores.
  OUT.summary.json        rows read, queries, step-check result, timings. Written last. It
                          does not show that the search finished: a stream that is cut short also
                          gets a summary. The job scripts check kmerseek's exit status and its
                          row count.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import polars as pl

COLUMNS = {
    "query_name": pl.Utf8,
    "target_name": pl.Utf8,
    "ksize": pl.Int64,
    "region_start": pl.Int64,
    "region_end": pl.Int64,
    "target_start": pl.Int64,
    "target_end": pl.Int64,
    "region_length": pl.Int64,
    "region_n_shared_kmers": pl.Int64,
    "region_n_mismatches": pl.Int64,
    "region_ka_bits": pl.Float64,
    "region_ka_evalue": pl.Float64,
    "region_n_chained": pl.Int64,
    "region_run_length": pl.Int64,
    "region_pr_same": pl.Float64,
    "region_run_evalue": pl.Float64,
    "region_evalue": pl.Float64,
    "region_evalue_source": pl.Utf8,
}
SCORES = ("run", "step", "ka")
DEFAULT_CUTOFFS = [x / 4 for x in range(-12, 5)]  # 10^-3 .. 10^1, quarter decades, 17 points
BIN_CUTS = {"le0.01": 0.01, "le1": 1.0, "le10": 10.0}
STEP_ONE_MINUS_EPS = 1e-12
STEP_REL_TOL = 1e-12


def step_factor_expr(p: pl.Expr) -> pl.Expr:
    """f(p) = (1-p)/(-ln p) with the Rust boundary rules (release build, evalue.rs:624-631).

    1 when 1-p < 1e-12 (this also covers p >= 1); 0 when p == 0 (Rust: 1/inf); NaN when p < 0
    or p is NaN (Rust: NaN < 1e-12 is false, then ln of a negative); null stays null.
    """
    one_minus = 1.0 - p
    return (
        pl.when(p.is_null()).then(None)
        .when(p.is_nan()).then(float("nan"))
        .when(one_minus < STEP_ONE_MINUS_EPS).then(1.0)
        .when(p == 0.0).then(0.0)
        .when(p < 0.0).then(float("nan"))
        .otherwise(one_minus / (-p.log()))
    )


def step_factor(p: float) -> float:
    """Scalar copy of step_factor_expr, for tests and fixtures."""
    if p != p:  # NaN
        return float("nan")
    one_minus = 1.0 - p
    if one_minus < STEP_ONE_MINUS_EPS:
        return 1.0
    if p == 0.0:
        return 0.0
    if p < 0.0:
        return float("nan")
    return one_minus / -math.log(p)


def score_regions(df: pl.DataFrame) -> pl.DataFrame:
    """Add run, step, ka, kachain, mixed, matched and the derived region columns."""
    present = lambda c: pl.col(c).is_not_null() & ~pl.col(c).is_nan()  # noqa: E731
    single = pl.col("region_n_chained").fill_null(1) <= 1
    run_ok = present("region_run_evalue") & present("region_pr_same")
    df = df.with_columns(
        pl.when(run_ok).then(pl.col("region_run_evalue")).alias("run"),
        pl.when(run_ok).then(pl.col("region_run_evalue") * step_factor_expr(pl.col("region_pr_same")))
        .alias("step"),
        pl.when(present("region_ka_evalue") & single).then(pl.col("region_ka_evalue")).alias("ka"),
        pl.when(present("region_ka_evalue") & ~single).then(pl.col("region_ka_evalue")).alias("kachain"),
        pl.when(present("region_evalue")).then(pl.col("region_evalue")).alias("mixed"),
        (pl.col("region_length") - pl.col("region_n_mismatches")).alias("a_proxy"),
    )
    # A step value that is NaN (p < 0) is not a score; p is in (0, 1] in every real search.
    df = df.with_columns(pl.when(pl.col("step").is_nan()).then(None).otherwise(pl.col("step")).alias("step"))
    return df.with_columns(
        (pl.col("run").is_not_null() & pl.col("step").is_not_null() & pl.col("ka").is_not_null()).alias("matched")
    )


def step_check(df: pl.DataFrame) -> dict:
    """Compare the rebuilt step value with kmerseek's own region_evalue on run_step rows."""
    rs = df.filter(pl.col("region_evalue_source") == "run_step")
    n = rs.height
    if n == 0:
        return {"n_run_step": 0, "n_bad": 0, "max_rel_diff": 0.0, "n_no_step": 0}
    both = rs.filter(pl.col("step").is_not_null() & pl.col("region_evalue").is_not_null())
    rel = (
        both.select(
            pl.when(pl.col("region_evalue") == pl.col("step")).then(0.0)
            .otherwise((pl.col("step") - pl.col("region_evalue")).abs()
                       / pl.max_horizontal(pl.col("region_evalue").abs(), pl.col("step").abs()))
            .alias("rel")
        )["rel"]
    )
    return {
        "n_run_step": n,
        "n_bad": int((rel > STEP_REL_TOL).sum()),
        "max_rel_diff": float(rel.max() or 0.0),
        "n_no_step": n - both.height,
    }


def mixed_check(df: pl.DataFrame) -> dict:
    """On ka and ka_chain rows region_evalue must equal region_ka_evalue."""
    k = df.filter(pl.col("region_evalue_source").is_in(["ka", "ka_chain"]))
    bad = k.filter(
        ~(pl.col("region_evalue") == pl.col("region_ka_evalue"))
        | pl.col("region_evalue").is_null() | pl.col("region_ka_evalue").is_null()
    ).height
    chain_mislabel = df.filter(
        ((pl.col("region_evalue_source") == "ka_chain") & (pl.col("region_n_chained") <= 1))
        | ((pl.col("region_evalue_source") == "ka") & (pl.col("region_n_chained") > 1))
    ).height
    return {"n_ka_rows": k.height, "n_ka_mismatch": bad, "n_chain_label_mismatch": chain_mislabel}


def pair_minima(df: pl.DataFrame) -> pl.DataFrame:
    m = pl.col("matched")
    aggs = []
    for s in SCORES:
        aggs.append(pl.col(s).filter(m).min().alias(f"{s}_m"))
        aggs.append(pl.col(s).min().alias(f"{s}_o"))
    aggs += [
        pl.col("kachain").min().alias("kachain_o"),
        pl.col("mixed").min().alias("mixed_o"),
        pl.len().cast(pl.Int64).alias("n_regions"),
        m.sum().cast(pl.Int64).alias("n_matched"),
    ]
    out = df.group_by(["query_name", "target_name"], maintain_order=True).agg(aggs)
    return out.rename({"query_name": "query", "target_name": "target"})


def query_stats(df: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    src = pl.col("region_evalue_source")
    reg = df.group_by("query_name", maintain_order=True).agg(
        pl.len().cast(pl.Int64).alias("n_regions"),
        (src == "ka").sum().cast(pl.Int64).alias("n_src_ka"),
        (src == "ka_chain").sum().cast(pl.Int64).alias("n_src_ka_chain"),
        (src == "run_step").sum().cast(pl.Int64).alias("n_src_run_step"),
        src.is_null().sum().cast(pl.Int64).alias("n_src_none"),
        pl.col("run").is_not_null().sum().cast(pl.Int64).alias("n_regions_run"),
        pl.col("ka").is_not_null().sum().cast(pl.Int64).alias("n_regions_ka"),
        pl.col("kachain").is_not_null().sum().cast(pl.Int64).alias("n_regions_kachain"),
        pl.col("matched").sum().cast(pl.Int64).alias("n_regions_matched"),
        (pl.col("region_n_chained") > 1).sum().cast(pl.Int64).alias("n_regions_chain"),
    )
    pq = pairs.group_by("query", maintain_order=True).agg(
        pl.len().cast(pl.Int64).alias("n_pairs"),
        pl.col("run_o").is_not_null().sum().cast(pl.Int64).alias("n_pairs_run"),
        pl.col("ka_o").is_not_null().sum().cast(pl.Int64).alias("n_pairs_ka"),
        pl.col("run_m").is_not_null().sum().cast(pl.Int64).alias("n_pairs_matched"),
        pl.col("kachain_o").is_not_null().sum().cast(pl.Int64).alias("n_pairs_kachain"),
    )
    return reg.rename({"query_name": "query"}).join(pq, on="query", how="left", maintain_order="left")


def region_counts(df: pl.DataFrame, cutoffs_log10: list[float]) -> pl.DataFrame:
    """Per query, score and set: regions with E <= 10^c at each cut-off (inclusive)."""
    exprs = []
    for s in SCORES + ("kachain",):
        for st in ("m", "o"):
            if s == "kachain" and st == "m":
                continue
            col = pl.col(s).filter(pl.col("matched")) if st == "m" else pl.col(s)
            for c in cutoffs_log10:
                exprs.append((col <= 10.0 ** c).sum().cast(pl.Int64).alias(f"{s}|{st}|{c:+.2f}"))
    wide = df.group_by("query_name", maintain_order=True).agg(exprs)
    long = wide.unpivot(index="query_name", variable_name="key", value_name="n_regions")
    return long.select(
        pl.col("query_name").alias("query"),
        pl.col("key").str.split("|").list.get(0).alias("score"),
        pl.col("key").str.split("|").list.get(1).alias("set"),
        pl.col("key").str.split("|").list.get(2).cast(pl.Float64).alias("cutoff_log10"),
        "n_regions",
    )


def _bin(col: pl.Expr, edges: list[float], labels: list[str]) -> pl.Expr:
    expr = pl.lit(labels[-1])
    for edge, label in reversed(list(zip(edges, labels[:-1]))):
        expr = pl.when(col < edge).then(pl.lit(label)).otherwise(expr)
    return pl.when(col.is_null()).then(pl.lit("na")).otherwise(expr)


LEN_EDGES = [1.0, 1.25, 2.0, 4.0]
LEN_LABELS = ["<1", "[1,1.25)", "[1.25,2)", "[2,4)", ">=4"]
SPAN_EDGES = [20, 50, 100, 200]
SPAN_LABELS = ["<20", "[20,50)", "[50,100)", "[100,200)", ">=200"]
P_EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
P_LABELS = ["[0,0.1)", "[0.1,0.2)", "[0.2,0.3)", "[0.3,0.4)", "[0.4,0.5)", "[0.5,0.6)",
            "[0.6,0.7)", "[0.7,0.8)", "[0.8,0.9)", "[0.9,1)", "1"]


def region_bins(df: pl.DataFrame) -> pl.DataFrame:
    k = pl.col("ksize").cast(pl.Float64)
    keyed = df.with_columns(
        pl.col("region_evalue_source").fill_null("none").alias("source"),
        (pl.col("region_n_chained").fill_null(1) > 1).alias("chained"),
        _bin(pl.col("a_proxy") / k, LEN_EDGES, LEN_LABELS).alias("a_over_k"),
        _bin(pl.col("region_run_length") / k, LEN_EDGES, LEN_LABELS).alias("l_over_k"),
        _bin(pl.col("region_length").cast(pl.Float64), SPAN_EDGES, SPAN_LABELS).alias("span"),
        _bin(pl.col("region_pr_same"), P_EDGES, P_LABELS).alias("p_bin"),
    )
    aggs = [pl.len().cast(pl.Int64).alias("n_regions"), pl.col("matched").sum().cast(pl.Int64).alias("n_matched")]
    for s in SCORES + ("kachain",):
        aggs.append(pl.col(s).is_not_null().sum().cast(pl.Int64).alias(f"n_{s}"))
        for name, t in BIN_CUTS.items():
            aggs.append((pl.col(s) <= t).sum().cast(pl.Int64).alias(f"n_{s}_{name}"))
            if s in SCORES:
                aggs.append((pl.col(s).filter(pl.col("matched")) <= t).sum().cast(pl.Int64)
                            .alias(f"n_{s}_m_{name}"))
    return keyed.group_by(["source", "chained", "a_over_k", "l_over_k", "span", "p_bin"]).agg(aggs)


def sample_regions(df: pl.DataFrame, cap: float, every: int) -> pl.DataFrame:
    low = pl.any_horizontal([pl.col(s) <= cap for s in SCORES])
    h = pl.concat_str(["query_name", "target_name", "region_start", "target_start"], separator="|").hash(seed=20261219)
    keep = df.with_columns(low.fill_null(False).alias("low_e"), ((h % every) == 0).alias("sampled"))
    keep = keep.filter(pl.col("low_e") | pl.col("sampled"))
    return keep.select(
        pl.col("query_name").alias("query"), pl.col("target_name").alias("target"),
        "ksize", "region_start", "region_end", "target_start", "target_end", "region_length",
        "region_n_mismatches", "a_proxy", "region_run_length", "region_n_shared_kmers",
        "region_n_chained", "region_pr_same", "run", "step", "ka", "kachain", "mixed",
        "region_ka_bits", "region_evalue_source", "matched", "low_e", "sampled",
    )


def parse_block(header: bytes, body: bytes) -> pl.DataFrame:
    return pl.read_csv(
        io.BytesIO(header + body),
        columns=list(COLUMNS),
        schema_overrides=COLUMNS,
        null_values=[""],
        infer_schema=False,
    )


def last_query_start(buf: bytes) -> int:
    """Byte offset of the first line of the last query in buf (buf ends with a newline).

    Returns 0 when the whole buffer is one query.
    """
    end = len(buf) - 1  # the final newline
    line_start = buf.rfind(b"\n", 0, end) + 1
    last_q = buf[line_start:buf.find(b",", line_start)]
    pos = line_start
    while pos > 0:
        prev_start = buf.rfind(b"\n", 0, pos - 1) + 1
        q = buf[prev_start:buf.find(b",", prev_start)]
        if q != last_q:
            return pos
        pos = prev_start
    return 0


class Reducer:
    def __init__(self, args):
        self.args = args
        self.cutoffs = args.cutoffs_log10
        self.parts = {k: [] for k in ("pairs", "queries", "region_counts", "regions_sample")}
        self.bins = None
        self.seen: set[str] = set()
        self.rows = 0
        self.step = {"n_run_step": 0, "n_bad": 0, "max_rel_diff": 0.0, "n_no_step": 0}
        self.mixed = {"n_ka_rows": 0, "n_ka_mismatch": 0, "n_chain_label_mismatch": 0}
        self.n_pairs_total = 0

    def reduce(self, header: bytes, body: bytes) -> None:
        if not body:
            return
        df = parse_block(header, body)
        self.rows += df.height
        queries = df["query_name"].unique().to_list()
        again = self.seen.intersection(queries)
        if again:
            raise SystemExit(f"reduce_regions.py: query {sorted(again)[0]} appears in two blocks; "
                             "kmerseek output is not grouped by query")
        self.seen.update(queries)
        df = score_regions(df)
        sc = step_check(df)
        self.step["n_run_step"] += sc["n_run_step"]
        self.step["n_bad"] += sc["n_bad"]
        self.step["n_no_step"] += sc["n_no_step"]
        self.step["max_rel_diff"] = max(self.step["max_rel_diff"], sc["max_rel_diff"])
        for k, v in mixed_check(df).items():
            self.mixed[k] += v
        pairs = pair_minima(df)
        self.n_pairs_total += pairs.height
        self.parts["queries"].append(query_stats(df, pairs))
        cap = self.args.pair_cap
        keep = pl.any_horizontal([pl.col(c) <= cap for c in
                                  ("run_m", "step_m", "ka_m", "run_o", "step_o", "ka_o", "kachain_o", "mixed_o")])
        self.parts["pairs"].append(pairs.filter(keep.fill_null(False)))
        self.parts["region_counts"].append(region_counts(df, self.cutoffs).filter(pl.col("n_regions") > 0))
        self.parts["regions_sample"].append(sample_regions(df, self.args.sample_cap, self.args.sample_every))
        b = region_bins(df)
        keys = ["source", "chained", "a_over_k", "l_over_k", "span", "p_bin"]
        self.bins = b if self.bins is None else pl.concat([self.bins, b]).group_by(keys).agg(pl.all().sum())

    def write(self, out: str, extra: dict) -> None:
        empty = {
            "pairs": {"query": pl.Utf8, "target": pl.Utf8},
            "queries": {"query": pl.Utf8},
            "region_counts": {"query": pl.Utf8},
            "regions_sample": {"query": pl.Utf8},
        }
        for name, frames in self.parts.items():
            df = pl.concat(frames) if frames else pl.DataFrame(schema=empty[name])
            df.write_parquet(f"{out}.{name}.parquet", compression="zstd")
        (self.bins if self.bins is not None else pl.DataFrame()).write_parquet(f"{out}.region_bins.parquet")
        summary = {
            "rows_read": self.rows,
            "queries_with_rows": len(self.seen),
            "pairs_total": self.n_pairs_total,
            "pair_cap": self.args.pair_cap,
            "sample_cap": self.args.sample_cap,
            "sample_every": self.args.sample_every,
            "cutoffs_log10": self.cutoffs,
            "step_check": self.step,
            "mixed_check": self.mixed,
            **extra,
        }
        Path(f"{out}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def run(stream, args) -> dict:
    t0 = time.time()
    red = Reducer(args)
    header = stream.readline()
    if not header:
        # kmerseek writes the header only with the first row: no rows at all.
        red.write(args.out_prefix, {"seconds": time.time() - t0, "empty_stream": True})
        return {"rows_read": 0}
    if not header.startswith(b"query_name,"):
        raise SystemExit(f"reduce_regions.py: unexpected header {header[:80]!r}")
    carry = b""
    while True:
        block = stream.read(args.block_bytes)
        if not block:
            break
        buf = carry + block
        cut = buf.rfind(b"\n") + 1
        if cut == 0:
            carry = buf
            continue
        complete, carry = buf[:cut], buf[cut:]
        split = last_query_start(complete)
        if split == 0:
            # One query fills the whole buffer: keep reading until it ends.
            carry = complete + carry
            continue
        red.reduce(header, complete[:split])
        carry = complete[split:] + carry
    if carry:
        if not carry.endswith(b"\n"):
            carry += b"\n"
        red.reduce(header, carry)
    red.write(args.out_prefix, {"seconds": round(time.time() - t0, 1), "empty_stream": False})
    return {"rows_read": red.rows}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--input", default="-", help="CSV file, or - for stdin (default)")
    ap.add_argument("--pair-cap", type=float, default=1000.0)
    ap.add_argument("--sample-cap", type=float, default=10.0)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--block-bytes", type=int, default=256 << 20)
    ap.add_argument("--cutoffs-log10", type=float, nargs="+", default=DEFAULT_CUTOFFS)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    if args.input == "-":
        run(sys.stdin.buffer, args)
    else:
        with open(args.input, "rb") as fh:
            run(fh, args)


if __name__ == "__main__":
    main()
