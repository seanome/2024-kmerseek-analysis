#!/usr/bin/env python3
"""Check reduce_regions.py against a direct count on a small saved search.

Reads the region CSV with the csv module only (no polars), takes each pair's minimum of each
score by hand, counts pairs (self pair excluded) and regions at E <= t for t in 0.001, 0.01,
0.1, 1 and 10, and compares with the reducer's tables for the same search. Exits non-zero on
any difference.

    direct_count_check.py --csv rel.csv.gz --reduced pilot/SETTING/release_reduced --out check.tsv
"""
import argparse
import csv
import gzip
import math
import sys

import polars as pl

CUTS = [0.001, 0.01, 0.1, 1.0, 10.0]


def fnum(x):
    return None if x == "" else float(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--reduced", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    best = {}
    regions = {(s, st): [0] * len(CUTS) for s in ("run", "step", "ka") for st in ("m", "o")}
    n_rows = 0
    opener = gzip.open if a.csv.endswith(".gz") else open
    with opener(a.csv, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            n_rows += 1
            p = fnum(r["region_pr_same"])
            run = fnum(r["region_run_evalue"])
            chained = int(r["region_n_chained"] or 1) > 1
            ka = None if chained else fnum(r["region_ka_evalue"])
            step = None
            if run is not None and p is not None:
                f = 1.0 if 1.0 - p < 1e-12 else (1.0 - p) / math.log(1.0 / p)
                step = run * f
            else:
                run = None
            vals = {"run": run, "step": step, "ka": ka}
            matched = all(v is not None for v in vals.values())
            key = (r["query_name"], r["target_name"])
            b = best.setdefault(key, {})
            for s, v in vals.items():
                if v is None:
                    continue
                b[(s, "o")] = min(b.get((s, "o"), math.inf), v)
                if matched:
                    b[(s, "m")] = min(b.get((s, "m"), math.inf), v)
                for i, t in enumerate(CUTS):
                    if v <= t:
                        regions[(s, "o")][i] += 1
                        if matched:
                            regions[(s, "m")][i] += 1
    pairs = pl.read_parquet(f"{a.reduced}.pairs.parquet").filter(pl.col("query") != pl.col("target"))
    rc = pl.read_parquet(f"{a.reduced}.region_counts.parquet")
    rows, bad = [], 0
    for s in ("run", "step", "ka"):
        for st in ("m", "o"):
            for i, t in enumerate(CUTS):
                direct = sum(1 for (q, tg), b in best.items() if q != tg and b.get((s, st), math.inf) <= t)
                got = int((pairs[f"{s}_{st}"] <= t).sum())
                d_reg = regions[(s, st)][i]
                g_reg = int(rc.filter((pl.col("score") == s) & (pl.col("set") == st)
                                      & ((pl.col("cutoff_log10") - math.log10(t)).abs() < 1e-9))["n_regions"].sum())
                ok = direct == got and d_reg == g_reg
                bad += not ok
                rows.append((s, st, t, direct, got, d_reg, g_reg, ok))
    with open(a.out, "w") as fh:
        fh.write("score\tset\tcutoff\tpairs_direct\tpairs_reducer\tregions_direct\tregions_reducer\tagree\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    print(f"{n_rows} rows, {len(best)} pairs; {len(rows) - bad} of {len(rows)} counts agree")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
