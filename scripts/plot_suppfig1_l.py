#!/usr/bin/env python3
"""Supplementary Fig. S1, panel l: k-mer occupancy in human, Swiss-Prot and UniRef50.

Panel c draws Swiss-Prot and UniRef50 only. This panel adds the human proteome, whose first
k with a nullomer is the smallest k to test, and shades the k-sizes to test (Olga,
2026-12-21). Rows, row order and database colours come from scripts/plot_suppfig1_24.py.

Inputs (tables/): suppfig1_kmer_occupancy.tsv, exact counts from tools/kmer_occupancy
(PR 271), and ksizes_to_test_24_alphabets.tsv.
Writes figures/sf1_test_three_databases.{pdf,svg,png}, a panel of its own (Olga, 2026-12-22).
With --panel-l: figures/suppfig1_24_alphabets_l.*, which scripts/assemble_suppfig1.py adds.

    python scripts/plot_suppfig1_l.py                standalone file, for Olga to place
    python scripts/plot_suppfig1_l.py --panel-l      panel l of the earlier figure
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

STEM = REPO / "figures/suppfig1_24_alphabets_l"
DATABASES = [("human", "Human", "black"), *s1.DATABASES]  # smallest database first
BAND = "#E9E9E9"
ROW, GROUP_GAP, DB_DY = 5.2, 3.8, 1.6  # mm
LEFT, AXIS_W, TOP, BOTTOM = 32.0, 132.0, 17.0, 9.0  # mm
KEY_GREY = "#7F7F7F"  # key marks that stand for every database


def draw(
    stem: Path = STEM,
    letter: str = "l",
    human_ink: str = "black",
    k_column: bool = True,
) -> None:
    """letter "" prints no panel letter; k_column prints the k to test right of the axis."""
    databases = [("human", "Human", human_ink), *DATABASES[1:]]
    occ = pl.read_csv(s1.OCCUPANCY, separator="\t")
    test = {r["alphabet"]: r for r in pl.read_csv(s1.KSIZES, separator="\t").to_dicts()}
    first = {(r["alphabet"], r["database"]): r for r in occ.to_dicts()}
    rows = s1.order_rows(occ.select("alphabet", "n_letters").unique())
    names = rows["alphabet"].to_list()
    s1.check(
        occ.height == len(first) == 72 and len(names) == 24 and set(test) == set(names),
        "expected 24 alphabets in three databases",
    )

    ys, groups, y, prev = [], [], 0.0, None
    for g in rows["size_group"]:
        if g != prev:
            groups.append((s1.SIZE_GROUPS[g][0], y + GROUP_GAP / 2))
            y, prev = y + GROUP_GAP, g
        ys.append(y + ROW / 2)
        y += ROW

    pf.use_style()
    mpl.rcParams["svg.hashsalt"] = "suppfig1_l"
    os.environ["SOURCE_DATE_EPOCH"] = "0"  # same bytes from the same inputs
    w, h = pf.TWO_COLUMN_MM, TOP + y + BOTTOM
    s1.check(h <= 170, f"page is {h:.0f} mm tall, over 170")
    fig = plt.figure(figsize=(w * pf.MM, h * pf.MM))
    ax = fig.add_axes((LEFT / w, BOTTOM / h, AXIS_W / w, y / h))
    ax.set_xlim(2.5, 35.5)
    ax.set_ylim(y, 0)
    left = {"transform": ax.get_yaxis_transform(), "ha": "right", "va": "center"}
    for text, yy in groups:
        ax.text(
            -0.01, yy, text, fontsize=5.5, style="italic", color=s1.GROUP_INK, **left
        )
    for name, yy in zip(names, ys):
        ax.text(-0.01, yy, name, fontsize=6, **left)
        lo = first[name, "human"]["k_first_nullomer"]
        hi = first[name, "uniref50"]["k_half_occupancy"]
        s1.check(
            (test[name]["k_min"], test[name]["k_max"], test[name]["n_ksizes"])
            == (lo, hi, hi - lo + 1),
            f"{name}: k-sizes to test differ from the counts",
        )
        ax.add_patch(
            Rectangle((lo, yy - 2.4), hi - lo, 4.8, facecolor=BAND, lw=0, zorder=0)
        )
        if k_column:
            ax.text(1.075, yy, f"{lo}–{hi}", fontsize=6, **left)
        for i, (db, _, ink) in enumerate(databases):
            r, yd = first[name, db], yy + (i - 1) * DB_DY
            k1, kh = r["k_first_nullomer"], r["k_half_occupancy"]
            s1.check(
                k1 < kh, f"{name}, {db}: first nullomer is not before half occupancy"
            )
            ax.plot([k1, kh], [yd, yd], color=ink, lw=0.8, zorder=1)
            ax.plot(k1, yd, "o", ms=2.8, mfc="white", mec=ink, mew=0.6, zorder=2)
            ax.plot(kh, yd, "o", ms=2.8, mfc=ink, mec=ink, mew=0.6, zorder=3)
            for k, dx, ha in ((k1, -2.6, "right"), (kh, 2.6, "left")):
                ax.annotate(str(k), (k, yd), xytext=(dx, 0), textcoords="offset points",
                            ha=ha, va="center_baseline", fontsize=5)  # fmt: skip
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(5, 36, 5))
    ax.set_xlabel(f"{s1.K}-mer size (residues)")

    def text_mm(x, yt, s, **kw):
        fig.text(x / w, 1 - yt / h, s, va="top", **kw)

    if letter:
        text_mm(1, 1.5, letter, fontsize=8, fontweight="bold")
    text_mm(LEFT, 1.8, f"Possible {s1.K}-mers that appear in each database", fontsize=7)
    if k_column:
        fig.text(
            (LEFT + 1.075 * AXIS_W) / w,
            1 - TOP / h,
            f"{s1.K}-mer sizes\nto test",
            fontsize=6,
            ha="right",
            va="bottom",
        )
    mark = {"color": KEY_GREY, "marker": "o", "ms": 2.8, "ls": "none", "mew": 0.6}
    leg = [(Line2D([], [], color=ink, lw=1.2), name) for _, name, ink in databases] + [
        (Line2D([], [], **mark, mfc="white"), f"first {s1.K}-mer size with a nullomer, a possible {s1.K}-mer that never appears"),
        (Line2D([], [], **mark), f"first {s1.K}-mer size where under half of the possible {s1.K}-mers appear"),
        (Patch(facecolor=BAND, lw=0), f"{s1.K}-mer sizes to test: human open circle to UniRef50 filled circle"),
    ]  # fmt: skip
    fig.legend([a for a, _ in leg], [b for _, b in leg], loc="upper left", ncol=2, frameon=False,
               bbox_to_anchor=(LEFT / w, 1 - 5.5 / h), fontsize=6, borderaxespad=0,
               handlelength=1.8, columnspacing=2.0)  # fmt: skip
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.svg/.png ({w} x {h:.1f} mm)")


if __name__ == "__main__":
    if "--panel-l" in sys.argv:
        draw()
    else:
        draw(REPO / "figures/sf1_test_three_databases", "", s1.HUMAN, k_column=False)
