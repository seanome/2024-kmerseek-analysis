#!/usr/bin/env python3
"""Older figures/SuppFig1.pdf, panel l: k-mer occupancy in human, Swiss-Prot and UniRef50.

Panel c of that figure draws Swiss-Prot and UniRef50 only. This panel adds the human proteome,
whose first k with a nullpeptide (a possible k-mer that never appears) is the smallest k to
test, and shades the k-sizes to test (Olga, 2026-12-21). Rows and row order come from scripts/plot_suppfig1_24.py.

Inputs (tables/): suppfig1_kmer_occupancy.tsv, exact counts from tools/kmer_occupancy
(PR 271), and ksizes_to_test_24_alphabets.tsv.
Writes figures/suppfig1_24_alphabets_l.{pdf,svg,png}, which scripts/assemble_suppfig1.py
adds to the earlier figure. The new Supplementary Fig. 1 has the same lines as its panel d.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

STEM = REPO / "figures/suppfig1_24_alphabets_l"
# This older panel keeps the colours it was drawn with; the new Supplementary Fig. 1 has others.
DATABASES = [  # smallest database first
    ("human", "Human", "black"),
    ("swissprot", "Swiss-Prot", "#D55E00"),
    ("uniref50", "UniRef50", "#4FA3D1"),
]
ROW, GROUP_GAP = 5.2, 3.8  # mm
LEFT, AXIS_W, TOP, BOTTOM = 32.0, 132.0, 17.0, 9.0  # mm


def draw(stem: Path = STEM) -> None:
    occ = s1.read_occupancy()
    test = {r["alphabet"]: r for r in pl.read_csv(s1.KSIZES, separator="\t").to_dicts()}
    rows = s1.order_rows(occ.select("alphabet", "n_letters").unique())
    names = rows["alphabet"].to_list()

    ys, groups, y, prev = [], [], 0.0, None
    for g in rows["size_group"]:
        if g != prev:
            groups.append((s1.SIZE_GROUPS[g][0], y + GROUP_GAP / 2))
            y, prev = y + GROUP_GAP, g
        ys.append(y + ROW / 2)
        y += ROW

    pf.use_style()
    mpl.rcParams["svg.hashsalt"] = "suppfig1_l"
    w, h = pf.TWO_COLUMN_MM, TOP + y + BOTTOM
    s1.check(h <= 170, f"page is {h:.0f} mm tall, over 170")
    fig = plt.figure(figsize=(w * pf.MM, h * pf.MM))
    ax = fig.add_axes((LEFT / w, BOTTOM / h, AXIS_W / w, y / h))
    ax.set_xlim(2.5, 35.5)
    s1.check(
        occ["k_first_nullpeptide"].min() > 2.5 and occ["k_half_occupancy"].max() < 35.5,
        "panel l: a k-mer size lies outside the k-mer size axis",
    )
    ax.set_ylim(y, 0)
    left = {"transform": ax.get_yaxis_transform(), "ha": "right", "va": "center"}
    for text, yy in groups:
        ax.text(
            -0.01, yy, text, fontsize=5.5, style="italic", color=s1.GROUP_INK, **left
        )
    s1.check(set(test) == set(names), "panel l: the k-sizes table has other alphabets")
    for name, yy in zip(names, ys):
        ax.text(-0.01, yy, name, fontsize=6, **left)
        k_test = f"{test[name]['k_min']}–{test[name]['k_max']}"
        ax.text(1.075, yy, k_test, fontsize=6, **left)
    s1.draw_databases(ax, ys, names, DATABASES)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(5, 36, 5))
    ax.set_xlabel(f"{s1.K}-mer size (residues)")

    def text_mm(x, yt, s, **kw):
        fig.text(x / w, 1 - yt / h, s, va="top", **kw)

    text_mm(1, 1.5, "l", fontsize=8, fontweight="bold")
    text_mm(LEFT, 1.8, f"Possible {s1.K}-mers that appear in each database", fontsize=7)
    fig.text(
        (LEFT + 1.075 * AXIS_W) / w,
        1 - TOP / h,
        f"{s1.K}-mer sizes\nto test",
        fontsize=6,
        ha="right",
        va="bottom",
    )
    mark = {"color": s1.KEY_GREY, "marker": "o", "ms": 2.8, "ls": "none", "mew": 0.6}
    leg = [(Line2D([], [], color=ink, lw=1.2), name) for _, name, ink in DATABASES] + [
        (Line2D([], [], **mark, mfc="white"), f"first {s1.K}-mer size with a nullpeptide, a possible {s1.K}-mer that never appears"),
        (Line2D([], [], **mark), f"first {s1.K}-mer size where under half of the possible {s1.K}-mers appear"),
        (Patch(facecolor=s1.BAND, lw=0), f"{s1.K}-mer sizes to test: human open circle to UniRef50 filled circle"),
    ]  # fmt: skip
    fig.legend([a for a, _ in leg], [b for _, b in leg], loc="upper left", ncol=2, frameon=False,
               bbox_to_anchor=(LEFT / w, 1 - 5.5 / h), fontsize=6, borderaxespad=0,
               handlelength=1.8, columnspacing=2.0)  # fmt: skip
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.svg/.png ({w} x {h:.1f} mm)")


if __name__ == "__main__":
    draw()
