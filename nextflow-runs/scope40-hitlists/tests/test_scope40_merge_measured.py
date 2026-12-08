#!/usr/bin/env python3
"""scope40_merge_measured.py against two made-up searches whose answer is known.

24 domains in six folds. Each fold has two domains in one family, one in a second family of
the same superfamily and one in a second superfamily, so each fold has two benchmark queries
(12 in all) and each can find one family member.

Search A reports E-values 1000 times too small: every domain hits three different-fold
domains at E = 0.001, 0.002, 0.003 and, for a benchmark query, its family member at 0.005.
On its own it ranks no relative above a wrong hit.
Search B is honest: a benchmark query hits its family member at E = 0.01, and every domain
hits two different-fold domains at E = 5 and 8.

Merged by reported E-value, A's wrong hits (0.001) outrank every family pair (smallest
E-value 0.005), so family sensitivity is 0. Merged by measured count, A's 0.001 becomes one
wrong hit per query (every domain of the other half has one at or below it), B's 0.01 becomes
0.01 / 5 of one hit in a half of 12, about 0.00017 per query, and the family pair ranks first:
family sensitivity 1 for all 12 queries.

Run: python tests/test_scope40_merge_measured.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

BIN = Path(__file__).resolve().parents[1] / "bin"
sys.path.insert(0, str(BIN))
import scope40_merge_measured as mm  # noqa: E402


def made_up():
    dom, a, b = [], [], []
    for f in range(1, 7):
        dom += [(f"d{f}a", f"a.{f}.1.1"), (f"d{f}b", f"a.{f}.1.1"), (f"d{f}c", f"a.{f}.1.2"), (f"d{f}d", f"a.{f}.2.1")]
    ids = [d for d, _ in dom]
    for i, (d, _) in enumerate(dom):
        other = [x for x in ids if x[1] != d[1]]
        for j, e in enumerate((0.001, 0.002, 0.003)):
            a.append((d, other[(i + j) % len(other)], e))
        for j, e in enumerate((5.0, 8.0)):
            b.append((d, other[(i + 7 + j) % len(other)], e))
        if d[2] in "ab":
            mate = d[:2] + ("b" if d[2] == "a" else "a")
            a.append((d, mate, 0.005))
            b.append((d, mate, 0.01))
    return dom, a, b


def write(tmp, dom, a, b):
    (tmp / "dom.tsv").write_text("domain_id\tscop_id\n" + "".join(f"{d}\t{s}\n" for d, s in dom))
    for name, hits in (("A", a), ("B", b)):
        pl.DataFrame(hits, schema=["query_domain", "target_domain", "region_evalue"], orient="row").write_parquet(
            tmp / f"{name}.parquet")


def main():
    # the straight-line rule, by hand: other half's wrong hits at E = 1, 10, 10, 100
    fp = np.array([1.0, 10.0, 10.0, 100.0])
    got = mm.measured_count([0.5, 1.0, 10 ** 0.5, 10.0, 10 ** 1.5, 100.0, 1e6, 0.0], fp)
    assert np.allclose(got, [0.5, 1.0, 1.5, 3.0, 3.5, 4.0, 4.0, 0.0]), got
    assert np.all(np.diff(mm.measured_count(np.logspace(-3, 3, 200), fp)) >= 0)
    assert mm.measured_count([1.0], np.array([])).tolist() == [0.0]
    for seed in (1, 2, 3):
        assert mm.halves(24, seed).sum() == 12

    dom, a, b = made_up()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write(tmp, dom, a, b)
        subprocess.run([sys.executable, str(BIN / "scope40_merge_measured.py"), "--domains", str(tmp / "dom.tsv"),
                        "--search", f"A={tmp / 'A.parquet'}", "--search", f"B={tmp / 'B.parquet'}",
                        "--seeds", "1,2", "--outdir", str(tmp / "out")], check=True, capture_output=True)
        s = pl.read_csv(tmp / "out" / "merge_summary.tsv", separator="\t").filter(pl.col("level") == "family")
        fam = dict(zip(s["list"], s["mean_sensitivity"]))
        assert s["n_queries"].to_list() == [12] * 5, s
        assert fam == {"single.A": 0.0, "single.B": 1.0, "merged_reported": 0.0,
                       "merged_measured_seed1": 1.0, "merged_measured_seed2": 1.0}, fam
        curve = pl.read_csv(tmp / "out" / "merged_measured_seed1.fp_per_query.tsv", separator="\t")
        assert curve.row(0)[:2] == (0, 0.0) and curve["sensitivity_family"][0] == 1.0, curve
        # 12 queries x (3 + 2) wrong hits, none shared between A and B
        assert curve["n_fp"][-1] == 60, curve
        rep = pl.read_csv(tmp / "out" / "merged_reported.fp_per_query.tsv", separator="\t")
        assert rep["sensitivity_family"][0] == 0.0 and rep["sensitivity_family"][-1] == 1.0, rep
    print("ok: measured_count by hand; merged lists give family 0 (reported) and 1 (measured)")


if __name__ == "__main__":
    main()
