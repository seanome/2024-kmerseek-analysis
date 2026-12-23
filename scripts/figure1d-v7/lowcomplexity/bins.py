"""Bins for the region-length and low-complexity tables of Figure 1d (analysis plan,
docs/figure1d-v7/analysis_plan.md, "Low complexity" and "Length bins").

All bins are fixed before any search output is read. A value of None or NaN gets the
label "missing", so it stays in the denominator instead of dropping out.
"""

from __future__ import annotations

import bisect
import math

# A/k and L/k (settings_manifest.json "length_bins"). Left edge closed, right edge open.
LENGTH_EDGES = [1.0, 1.25, 2.0, 4.0]
LENGTH_LABELS = ["<1", "[1,1.25)", "[1.25,2)", "[2,4)", ">=4"]

# w = alpha / (A + alpha). Not in the manifest; added 2026-12-19 before any result
# (see the plan's "Changes after this commit"). With 2 classes and k = 15, w is at most
# 4 / (4 + 15) = 0.21, with 3 classes 6 / (6 + 15) = 0.29; under protein20 with k = 4 it can reach 40 / 44 = 0.91.
W_EDGES = [0.05, 0.1, 0.25, 0.5]
W_LABELS = ["[0,0.05)", "[0.05,0.1)", "[0.1,0.25)", "[0.25,0.5)", "[0.5,1]"]

# Region span on the query, residues. Same date and reason as W_EDGES.
SPAN_EDGES = [30, 60, 120, 240]
SPAN_LABELS = ["<30", "[30,60)", "[60,120)", "[120,240)", ">=240"]

# SEG overlap on the more-masked side (settings_manifest.json "overlap_bins").
OVERLAP_LABELS = ["0", "(0,0.5)", ">=0.5"]

MISSING = "missing"


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _bin(x, edges, labels) -> str:
    if _missing(x):
        return MISSING
    return labels[bisect.bisect_right(edges, x)]


def length_bin(count, k: int) -> str:
    """Bin A/k or L/k."""
    if _missing(count):
        return MISSING
    return _bin(count / k, LENGTH_EDGES, LENGTH_LABELS)


def w_bin(w) -> str:
    return _bin(w, W_EDGES, W_LABELS)


def span_bin(span) -> str:
    return _bin(span, SPAN_EDGES, SPAN_LABELS)


def overlap_bin(fraction) -> str:
    if _missing(fraction):
        return MISSING
    if fraction == 0:
        return "0"
    return "(0,0.5)" if fraction < 0.5 else ">=0.5"


def masked_overlap(intervals: list[tuple[int, int]], start: int, end: int) -> float | None:
    """Share of [start, end) covered by masked intervals, each [s, e) 0-based and not
    overlapping one another (segmasker's output). None for an empty region."""
    if end <= start:
        return None
    covered = 0
    for s, e in intervals:
        covered += max(0, min(e, end) - max(s, start))
    return covered / (end - start)


def more_masked_side(
    q_intervals: list[tuple[int, int]],
    q_start: int,
    q_end: int,
    t_intervals: list[tuple[int, int]],
    t_start: int,
    t_end: int,
) -> float | None:
    """SEG overlap of a region on whichever side, query or target, is more masked."""
    sides = [masked_overlap(q_intervals, q_start, q_end), masked_overlap(t_intervals, t_start, t_end)]
    sides = [s for s in sides if s is not None]
    return max(sides) if sides else None
