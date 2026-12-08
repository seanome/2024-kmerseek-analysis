#!/usr/bin/env python3
"""scope40_run_evalue_fit.py against made-up E-values whose answer is known.

Case 1, the line. 1,000 queries. Their different-fold E-values are 5 x j / 1000 for j = 1 to
20,000, so a cut-off x lets in floor(200 x) hits, x / 5 per query: every reported value is 5
times too large. The fit must give c = 1/5 and b = 1 (to 1%: the floor moves each point by
less than one hit in 200 x), and a reported 5 becomes 1.

Case 2, which half a hit is fitted from. Two halves of 1,000 queries each. Queries of the
first half report values 10 times too large (10 x j / 1000), those of the second half 2 times
too large (2 x j / 1000). A hit of the first half is corrected with the second half's line
(c = 1/2), so its reported 10 becomes 5, not 1; a hit of the second half is corrected with
the first half's line (c = 1/10), so its reported 2 becomes 0.2. If the script fitted each
half on itself, both would become 1.

Case 3, no line. A half with fewer than 10 different-fold hits gives no line, and the other
half's hits get NaN, not an uncorrected value.

Run: python tests/test_scope40_run_evalue_fit.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
import scope40_run_evalue_fit as rf  # noqa: E402


def close(got, want, tol=0.01):
    assert abs(got - want) <= tol * abs(want), (got, want)


def main():
    j = np.arange(1, 20001)
    c, b, n_points = rf.fit_line(5 * j / 1000, 1000)
    close(c, 0.2), close(b, 1.0)
    # cut-offs with 0.01 to 10 hits per query are reported 0.05 to 50: 10^(-5/4) ... 10^(6/4)
    assert n_points == 12, n_points

    first, second = 10 * j / 1000, 2 * j / 1000
    scores = np.concatenate([first, second])
    in_second = np.concatenate([np.zeros(len(j), bool), np.ones(len(j), bool)])
    fitted, lines = rf.cross_fit(scores, in_second, 1000, 1000)
    by_half = {fit_second: (c, b) for fit_second, c, b, _, _ in lines}
    close(by_half[False][0], 0.1), close(by_half[True][0], 0.5)
    close(fitted[999], 5.0)             # first half, reported 10, second half's line
    close(fitted[len(j) + 999], 0.2)    # second half, reported 2, first half's line

    few = np.concatenate([first, [0.5, 1.0, 2.0]])
    in_second = np.concatenate([np.zeros(len(j), bool), np.ones(3, bool)])
    fitted, lines = rf.cross_fit(few, in_second, 1000, 1000)
    assert np.isnan(fitted[: len(j)]).all() and np.isfinite(fitted[len(j):]).all()
    assert lines[1][1] is None

    rows = rf.check_rows(1, scores, rf.cross_fit(scores, np.concatenate(
        [np.zeros(len(j), bool), np.ones(len(j), bool)]), 1000, 1000)[0], 2000)
    one = rows.filter((rows["cutoff"] - 1.0).abs() < 1e-9)
    # before: 100 + 500 hits at reported <= 1 over 2,000 queries = 0.3 per query
    assert one["n_fp_before"][0] == 600 and abs(one["before"][0] - 0.3) < 1e-12
    print("ok: line fitted to 1%, each half corrected with the other half's line, NaN with no line")


if __name__ == "__main__":
    main()
