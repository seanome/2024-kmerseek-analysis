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
    superfamily_rule()
    print("ok: the superfamily rule matches three hand-worked lists")


# --fp-rule different-superfamily, against three more hand-worked lists. Five domains:
# D1 and D2 in one family, D3 in the same superfamily, D4 in the same fold but another
# superfamily, D5 in another fold. The benchmark queries are D1 and D2. D1 can find 1 family
# member (D2), 1 superfamily member outside its family (D3) and 1 fold member outside its
# superfamily (D4); D2 finds D1 and never D3 or D4. Lower score is better.
SF_DOMAINS = [("D1", "a.1.1.1"), ("D2", "a.1.1.1"), ("D3", "a.1.1.2"), ("D4", "a.1.2.1"), ("D5", "b.1.1.1")]
SF_HITS = [("D1", "D2", 0.001), ("D2", "D1", 0.002), ("D1", "D4", 0.01), ("D1", "D3", 0.1), ("D1", "D5", 1)]
SF_TIE = [h if h[:2] != ("D1", "D4") else ("D1", "D4", 0.1) for h in SF_HITS]
SF_NO_D4 = [h for h in SF_HITS if h[:2] != ("D1", "D4")]
# n_fp, fp_per_query, worst score in the list, family, superfamily, fold (None: not written)
DEFAULT_ROWS = [(0, 0.0, 0.1, 1.0, 0.5, 0.5), (1, 0.5, 1.0, 1.0, 0.5, 0.5)]
SF_ROWS = [(0, 0.0, 0.002, 1.0, 0.0, None), (1, 0.5, 0.1, 1.0, 0.5, None), (2, 1.0, 1.0, 1.0, 0.5, None)]


def sf_curve(tmp, hits, rule):
    (tmp / "dom.tsv").write_text("domain_id\tscop_id\n" + "".join(f"{d}\t{s}\n" for d, s in SF_DOMAINS))
    (tmp / "hits.tsv").write_text("".join(f"{q}\t{t}\t{s}\t0\n" for q, t, s in hits))
    dom = sc.domain_table(tmp / "dom.tsv")
    h = sc.label(sc.read_hits(tmp / "hits.tsv", "bits", ["query", "target", "bits", "evalue"], dom,
                              False, False), dom)
    codes = sc.query_codes(dom)
    assert sorted(dom.filter(pl.col("idx").is_in(codes.to_list()))["domain_id"]) == ["D1", "D2"]
    kw = {} if rule is None else {"rule": rule}  # None: call as the code before --fp-rule did
    fq = sc.fp_per_query(h, dom, False, codes, **kw)
    chk = sc.evalue_check(h, codes, **kw)
    at = dict(zip([round(e, 6) for e in chk["reported_evalue"]], zip(chk["n_fp"], chk["measured_fp_per_query"])))
    return [tuple(r[:6]) for r in fq.iter_rows()], (at[0.01], at[1.0])


def close(got, want):
    """Rows equal, floats within 1e-12, None only where None is expected."""
    return len(got) == len(want) and all(
        len(g) == len(w) and all((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)
                                 for a, b in zip(g, w)) for g, w in zip(got, want))


def superfamily_rule():
    import os
    default_only = os.environ.get("SF_TESTS_DEFAULT_ONLY") == "1"  # run on the scorer before --fp-rule
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for rule in ([None] if default_only else [None, "different-fold"]):
            # test 1, default rule: one different-fold hit (D1 -> D5); D1 -> D4 is a true fold hit
            rows, chk = sf_curve(tmp, SF_HITS, rule)
            assert close(rows, DEFAULT_ROWS), ("test 1 default", rule, rows)
            assert chk == ((0, 0.0), (1, 0.5)), ("test 1 default E-value check", rule, chk)
            # test 2, default rule: the tie between D1 -> D4 and D1 -> D3 changes nothing
            rows, _ = sf_curve(tmp, SF_TIE, rule)
            assert close(rows, DEFAULT_ROWS), ("test 2 default", rule, rows)
        if default_only:
            return
        # test 1, superfamily rule: D1 -> D4 (same fold, other superfamily) is false too
        rows, chk = sf_curve(tmp, SF_HITS, "different-superfamily")
        assert close(rows, SF_ROWS), ("test 1 superfamily", rows)
        assert chk == ((1, 0.5), (2, 1.0)), ("test 1 superfamily E-value check", chk)
        # test 2, superfamily rule: at the tie the false hit D1 -> D4 sorts before D1 -> D3, so
        # the first row has superfamily 0.0, not 0.5
        rows, _ = sf_curve(tmp, SF_TIE, "different-superfamily")
        assert close(rows, SF_ROWS), ("test 2 superfamily", rows)
        # test 3: with no same-fold, other-superfamily hit, both rules give the same n_fp,
        # family and superfamily on every row
        a, _ = sf_curve(tmp, SF_NO_D4, "different-fold")
        b, _ = sf_curve(tmp, SF_NO_D4, "different-superfamily")
        assert [(r[0], r[3], r[4]) for r in a] == [(r[0], r[3], r[4]) for r in b], ("test 3", a, b)


if __name__ == "__main__":
    main()
