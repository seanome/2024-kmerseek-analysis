#!/usr/bin/env python3
"""scope40_curves.py's false positives per query, against a hit list worked out by hand.

Eight made-up domains in two folds. In each fold: two domains in one family, one in a second
family of the same superfamily, one in a second superfamily. Only the two domains of the
first family have another member at all three levels, so the four queries are A1, A2, B1, B2,
and each can find 1 family member, 1 superfamily member and 1 fold member.

Hits, best score first (higher is better), false positives first among equal scores:
  10   A1 -> A2  family        family found 1 of 4 queries' shares
  9.5  A2 -> B3  different fold, 1st
  9    A1 -> B1  different fold, 2nd
  9    A2 -> A1  family        2
  8    A1 -> A3  superfamily   1
  7    A1 -> A4  fold          1
  5    B1 -> B2  family        3
  4    B1 -> A1  different fold, 3rd
Left out by the rules: A3 -> B1 (A3 is not a benchmark query), B2 -> B2 (self), A1 -> X9
(not in the domain list).

Run: python tests/test_scope40_curves.py
"""
import sys
import tempfile
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import scope40_curves as sc  # noqa: E402

DOMAINS = [("A1", "a.1.1.1"), ("A2", "a.1.1.1"), ("A3", "a.1.1.2"), ("A4", "a.1.2.1"),
           ("B1", "b.1.1.1"), ("B2", "b.1.1.1"), ("B3", "b.1.1.2"), ("B4", "b.1.2.1")]
HITS = [("A1", "A2", 10), ("A2", "B3", 9.5), ("A1", "B1", 9), ("A2", "A1", 9), ("A1", "A3", 8),
        ("A1", "A4", 7), ("B1", "B2", 5), ("B1", "A1", 4), ("A3", "B1", 20), ("B2", "B2", 99),
        ("A1", "X9", 50)]
# n_fp, fp_per_query, worst score in the list, family, superfamily, fold
EXPECTED = [(0, 0.0, 10.0, 0.25, 0.0, 0.0), (1, 0.25, 9.5, 0.25, 0.0, 0.0),
            (2, 0.5, 5.0, 0.75, 0.25, 0.25), (3, 0.75, 4.0, 0.75, 0.25, 0.25)]


def curve(tmp, hits, higher_first, queries=None):
    (tmp / "dom.tsv").write_text("domain_id\tscop_id\n" + "".join(f"{d}\t{s}\n" for d, s in DOMAINS))
    (tmp / "hits.tsv").write_text("".join(f"{q}\t{t}\t{s}\t0\n" for q, t, s in hits))
    dom = sc.domain_table(tmp / "dom.tsv")
    h = sc.label(sc.read_hits(tmp / "hits.tsv", "bits", ["query", "target", "bits", "evalue"], dom,
                              False, higher_first), dom)
    return h, dom, sc.query_codes(dom, queries)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        h, dom, codes = curve(tmp, HITS, True)
        assert sorted(dom.filter(pl.col("idx").is_in(codes.to_list()))["domain_id"]) == ["A1", "A2", "B1", "B2"]
        got = sc.fp_per_query(h, dom, True, codes)
        rows = [tuple(r[:6]) for r in got.iter_rows()]
        assert rows == EXPECTED, rows
        assert got["n_queries"].to_list() == [4, 4, 4, 4]

        # the same list as E-values (lower is better): score -> 100 / score
        as_e = [(q, t, 100 / s) for q, t, s in HITS]
        h, dom, codes = curve(tmp, as_e, False)
        low = sc.fp_per_query(h, dom, False, codes)
        assert [tuple(r[3:6]) for r in low.iter_rows()] == [r[3:] for r in EXPECTED], low
        # false positives of the four queries have E = 100/9.5, 100/9, 100/4 = 10.5, 11.1, 25
        chk = sc.evalue_check(h, codes)
        at = dict(zip([round(e, 6) for e in chk["reported_evalue"]], chk["n_fp"]))
        assert (at[10.0], at[17.782794], at[100.0], at[1.0]) == (0, 2, 3, 0), at
        assert chk["n_hits_with_score"][0] == 8

        # best hit of all is a false positive: the n_fp = 0 row is all zeros
        h, dom, codes = curve(tmp, [("A1", "B1", 9), ("A1", "A2", 5)], True)
        first = sc.fp_per_query(h, dom, True, codes).row(0)
        assert first[:2] == (0, 0.0) and first[2] is None and first[3:6] == (0.0, 0.0, 0.0), first

        # --queries keeps only the named benchmark queries: A1 alone
        (tmp / "q.txt").write_text("NAME\tSCOP\nA1\ta.1.1.1\nA3\ta.1.1.2\n")
        h, dom, codes = curve(tmp, HITS, True, tmp / "q.txt")
        one = sc.fp_per_query(h, dom, True, codes)
        assert [tuple(r[:6]) for r in one.iter_rows()] == [(0, 0.0, 10.0, 1.0, 0.0, 0.0),
                                                            (1, 1.0, 7.0, 1.0, 1.0, 1.0)], one
    print("ok: fp_per_query and evalue_check match the hand-worked list")


if __name__ == "__main__":
    main()
