#!/usr/bin/env python3
"""Draw the 24 amino-acid alphabets: panels a, c, d and e of the new Supplementary Fig. 1 with
--sf1 (from the saved tables), or the older five-panel figure without it (not as committed; see LAYOUTS).

Layout adapted from plot_suppfig1_alphabets.py at 79a38a65.
Panel c (k-mer occupancy) replaced the notebook 274 seed lengths on 2026-12-21; that panel is
still drawn by plot_sf3cd.py. Its counts come from PR 271.
Definitions: seanome/kmerseek at 22fc998a8d00e24faf9db6e4a6e25c8f95a727c3.
Original 19 measurements: suppfig1 worktree at 2c9ecfad.
Run this script with numpy, polars, matplotlib and seaborn installed.
Without --sf1 the original Pfam pair alignments are required at PFAM_PAIRS below, and
tables/suppfig1_24_values.csv is rewritten.
Missing human seed measurements remain null, displayed as an em dash.
"""

from __future__ import annotations

import math
import re
import sys
import textwrap
from pathlib import Path

import matplotlib as mpl

# Agg on every machine: the Mac's own backend rounds the canvas to whole pixels, which
# saved a 183 mm figure as 182.88 mm there and 183 mm on Linux.
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import polars as pl
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import hp_conservation_utils as hc  # noqa: E402
import plot_suppfig1_bits_range as bits_range  # noqa: E402
import pubfig as pf  # noqa: E402
from share_colours import ShareColours  # noqa: E402

# Panel c: exact k-mer counts from tools/kmer_occupancy (PR 271).
OCCUPANCY = REPO / "tables/suppfig1_kmer_occupancy.tsv"
KSIZES = REPO / "tables/ksizes_to_test_24_alphabets.tsv"
SWISSPROT_COUNTS = REPO / "tables/swissprot_2026_03_residue_counts.csv"
PFAM_PAIRS = Path("/Users/olga/data/pfam/230_pfam_seed_pair_class_agreement.parquet")
FIG = REPO / "figures"
STANDARD = "ACDEFGHIKLMNPQRSTVWY"
MIN_COLS = 50

# Rows: size groups top to bottom, gap between groups; within a group, more letters first,
# ties alphabetical.
SIZE_GROUPS = [
    ("20 letters", 20, 20),
    ("12–18 letters", 12, 18),
    ("4–8 letters", 4, 8),
    ("2–3 letters", 2, 3),
    ("control", None, None),  # cys2 alone, last (2026-12-22)
]
CONTROL = "cys2"

# One meaning per colour within a panel. Both: one colour per database. UniRef50 is
# Seanome's Dark Marine (Olga, 2026-12-23). Human is the brown of PR 271's figures: the dark
# grey it had is as dark as Dark Marine, and the two lines looked alike. Older five-panel figure: purple = a measured value of an alphabet, light
# grey = the log2(n) reference, the two teals in a only separate neighbours. New figure:
# teal in a = the class's share of residues (share_colours.py).
PURPLE = "#7B3294"
REF_GREY = "#8C8C8C"
JOIN = "#CFCFCF"
GUIDE = "#E6E6E6"
# Seanome teals, as light as the two blues they replace (2026-12-22)
TEAL_LIGHT = "#ACD3CE"
TEAL_DARK = "#62B8B0"
GROUP_INK = "#595959"
MONO = "Courier New"
# Arial Italic. A plain $k$ is upright: nature.mplstyle sets mathtext.default to regular.
K = r"$\mathit{k}$"
DATABASES = [  # top to bottom within a row of c, smallest database first
    ("swissprot", "Swiss-Prot", "#D55E00"),
    ("uniref50", "UniRef50", "#18495A"),
]
DB_DY_MM = 1.8  # between the database lines of one row in c
BOX_MM = 4.8  # the grey box around a row's three database lines (draw_databases)
CIRCLE = {"ms": 2.8, "mew": 0.6}  # its open and filled circles, in points
BAND = "#E9E9E9"  # the k-mer sizes to test (draw_databases)
KEY_GREY = "#7F7F7F"  # key marks that stand for every database

# Layout, mm at printed size (183 mm, two columns).
W_MM = pf.TWO_COLUMN_MM
COLS = {  # left edge, width
    "a": (27.0, 51.0),
    "b": (82.0, 21.0),
    "c": (108.0, 27.0),
    "d": (147.0, 13.5),
    "e": (169.0, 13.0),
}
COUNT_X_MM = 8.0  # the "k to test" column, this far right of panel c
KSTAR_X_MM = 1.2  # the k* column, this far left of panel e
ROW_MM = 4.6
GROUP_GAP_MM = 4.2
TOP_MM = 33.5  # panel titles and keys
BOTTOM_MM = 9.0  # x axes
BAR_MM = 3.0
HUMAN_DY_MM = 1.2
# the human proteome: a line in the new figure, a diamond in b and c of the older one
HUMAN = "#6B4226"
UNIREF50_BITS = REPO / "tables/kstar_swissprot_vs_uniref50.tsv"
KEY_X_MM = {
    "a": 27.0,
    "b": 82.0,
    "c": 108.0,
    "d": 147.0,
    "e": 163.6,
}  # left edge of each key
KEY_LINE_MM = 2.12  # 5.5 pt text
KEY_GAP_MM = 0.45
# a's key is short, so its title and key sit low, next to the bars they explain.
A_TITLE_MM = 21.0
KEY_TOP_MM = {"a": 26.6, "b": 6.8, "c": 6.8, "d": 13.2, "e": 13.2}
# Two layouts. "abcde" is the older five-column table, with later colours, row order and
# marks; the committed figure is from commit dadfd970. "asck" is the top row of the new
# Supplementary Fig. 1 (2026-12-22): 7.2 inches wide. "a" is coloured by class share
# (share_colours.py). "s" is the same-class share expected by chance, which only this layout
# has. "c" has human, Swiss-Prot and UniRef50 (draw_databases), with the number of k-mer
# sizes to test beside it. "k" is the same sizes in bits per k-mer
# (plot_suppfig1_bits_range.py, 2026-12-24). "letter" gives the letters printed: a, c, d, e.
LAYOUTS = {
    "abcde": {
        # top: 7 mm more than TOP_MM, for the UniRef50 entry added to b's key
        "w": W_MM, "cols": COLS, "row": ROW_MM, "gap": GROUP_GAP_MM, "top": TOP_MM + 7.0,
        "bar": BAR_MM, "key_x": KEY_X_MM,
        "key_top": KEY_TOP_MM, "a_title": A_TITLE_MM, "k_lim": (3.3, 42),
        "wrap": {"a": 99, "b": 17, "c": 34, "d": 13, "e": 21},
    },
    "asck": {
        "w": 7.2 * 25.4,
        "cols": {"a": (27.0, 49.0), "s": (80.5, 15.0), "c": (101.5, 31.0), "k": (145.0, 36.0)},
        "letter": {"s": "c", "c": "d", "k": "e"},
        "row": 4.8, "box": 4.5, "circle": {"ms": 1.9, "mew": 0.5}, "gap": 2.6, "top": 26.2, "bar": 2.6,
        "key_x": {"a": 27.0, "s": 80.5, "c": 101.5, "k": 145.0},
        "key_top": {"a": 14.0, "s": 6.8, "c": 6.8, "k": 4.6}, "a_title": 8.4,
        "k_lim": (1, 37), "wrap": {"a": 99, "s": 19, "c": 44, "k": 44},
    },
}  # fmt: skip
CHANCE = REPO / "figures/suppfig1_24_alphabets_f_by_identity_chance.csv"
PAIR_COUNTS = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
# asck: the number of k-mer sizes to test, this far right of the k-mer size axis
N_SIZES_COL_MM = 7.7


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP, figure not drawn: " + msg)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def order_rows(t: pl.DataFrame) -> pl.DataFrame:
    group = pl.lit(None, dtype=pl.Int64)
    for i, (_, lo, hi) in enumerate(SIZE_GROUPS[:-1]):
        group = pl.when(pl.col("n_letters").is_between(lo, hi)).then(i).otherwise(group)
    group = (
        pl.when(pl.col("alphabet") == CONTROL)
        .then(len(SIZE_GROUPS) - 1)
        .otherwise(group)
    )
    return t.with_columns(group.alias("size_group")).sort(
        ["size_group", "n_letters", "alphabet"], descending=[False, True, False]
    )


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def row_positions(
    t: pl.DataFrame, row_mm: float = ROW_MM, gap_mm: float = GROUP_GAP_MM
) -> tuple[list[float], list[tuple[str, float]], float]:
    """y (mm from the top of the row block) of each row's centre, and of each group label."""
    ys, labels, y, prev = [], [], 0.0, None
    for g in t["size_group"].to_list():
        if g != prev:
            y += gap_mm
            labels.append((SIZE_GROUPS[g][0], y - gap_mm / 2))
            prev = g
        ys.append(y + row_mm / 2)
        y += row_mm
    return ys, labels, y


def check_class_shares(t: pl.DataFrame) -> None:
    """Stop if a saved class share is not the share in the Swiss-Prot residue counts."""
    counts = dict(pl.read_csv(SWISSPROT_COUNTS).iter_rows())
    total = sum(counts.values())
    for name, classes, shares in t.select(
        "alphabet", "classes", "class_shares"
    ).iter_rows():
        letters, values = classes.split(), [float(v) for v in shares.split()]
        check(
            len(letters) == len(values),
            f"{name} has {len(letters)} classes but {len(values)} class shares",
        )
        for c, share in zip(letters, values):  # saved with 6 decimals
            check(set(c) <= set(counts), f"{name}: class {c} has an unknown residue")
            check(
                abs(sum(counts[r] for r in c) / total - share) < 1e-6,
                f"{name}: share of class {c} differs from {SWISSPROT_COUNTS.name}",
            )


def draw_class_boxes(ax, t, ys, axis_mm, bar_mm, colours=None) -> None:
    """One box per class, in rows at ys on an x axis of 0 to 100 that is axis_mm wide.

    A box is as wide as its class's share of residues. With colours (ShareColours) its
    colour shows the share too; without, the boxes alternate between two teals.
    The letters of a class are printed in its box, or above it when they do not fit. With
    colours they are printed in the box at 5 pt where 5.5 pt does not fit, and a letter above
    the bar must stand over its own box.
    """
    mm_per_pct = axis_mm / 100
    char_mm = 5.5 / 72 * 25.4 * 0.6  # Courier New advance is 0.6 em
    out_char_mm = 5 / 72 * 25.4 * 0.6
    for y, cls, shares in zip(ys, t["classes"].to_list(), t["class_shares"].to_list()):
        x = 0.0
        prev_right = -1.0  # right edge (in %) of the last label printed above this bar
        prev_label = None
        prev_room = 0.0  # how far (in %) that label can still move left
        above = []  # the labels printed above this bar, each with the ends of its box
        for i, (c, q) in enumerate(zip(cls.split(), map(float, shares.split()))):
            w = 100 * q
            fill, ink = (TEAL_LIGHT if i % 2 == 0 else TEAL_DARK), "black"
            if colours is not None:
                fill, ink = colours.fill_and_ink(q)
            ax.add_patch(
                Rectangle(
                    (x, y - bar_mm / 2),
                    w,
                    bar_mm,
                    facecolor=fill,
                    edgecolor="white",
                    lw=0.4,
                )
            )
            roomy = len(c) * char_mm + 0.3 <= w * mm_per_pct
            tight = colours is not None and len(c) * out_char_mm <= w * mm_per_pct
            if roomy or tight:
                ax.text(
                    x + w / 2,
                    y,
                    c,
                    ha="center",
                    va="center",
                    family=MONO,
                    fontsize=5.5 if roomy else 5,
                    color=ink,
                )
            else:
                # Too narrow: print the residues just above the segment, moved right only
                # as far as needed to clear the previous label above this bar.
                half = len(c) * out_char_mm / mm_per_pct / 2
                cx = min(
                    max(x + w / 2, prev_right + 0.25 / mm_per_pct + half), 100 - half
                )
                check(
                    abs(cx - (x + w / 2)) * mm_per_pct <= 1.5,
                    f"label {c} in row {y} would sit {abs(cx - (x + w / 2)) * mm_per_pct:.1f} mm from its segment",
                )
                label = ax.text(
                    cx,
                    y - bar_mm / 2 - 0.15,
                    c,
                    ha="center",
                    va="bottom",
                    family=MONO,
                    fontsize=5,
                )
                push = cx - (x + w / 2)
                room = max(0.0, cx - half - prev_right - 0.25 / mm_per_pct)
                if colours is not None and push > 0 and prev_label is not None:
                    # Two narrow boxes side by side (C and W): each label gives way by half,
                    # so that each stays over its own box. The left one moves only as far
                    # as the label before it allows.
                    shift = min(push / 2, prev_room)
                    px, py = prev_label.get_position()
                    prev_label.set_position((px - shift, py))
                    label.set_x(cx - shift)
                    cx -= shift
                prev_label, prev_room = label, room
                prev_right = cx + half
                above.append((label, x, x + w))
            x += w
        check(abs(x - 100) < 1e-3, f"class shares do not sum to 100% in row {y}")
        for label, left, right in above if colours is not None else []:
            cx = label.get_position()[0]
            off = max(left - cx, cx - right) * mm_per_pct
            check(
                off <= 0.1,
                f"label {label.get_text()} in row {y} stands {off:.2f} mm outside its own box",
            )


def draw_databases(ax, ys, names, databases, box_mm=BOX_MM, circle=CIRCLE) -> None:
    """Three lines per alphabet, one for each database, over a grey box.

    A line runs from the first k with a nullomer (open circle) to the first k where under
    half of the possible k-mers appear (filled). The box is the k-mer sizes to test: from
    the human open circle to the UniRef50 filled circle. It is box_mm high,
    which must be less than the row, or the boxes of two alphabets touch.
    """
    check(
        min(b - a for a, b in zip(ys, ys[1:])) - box_mm >= 0.15,
        "the grey boxes of two rows touch",
    )
    occ = pl.read_csv(OCCUPANCY, separator="\t")
    test = {r["alphabet"]: r for r in pl.read_csv(KSIZES, separator="\t").to_dicts()}
    first = {(r["alphabet"], r["database"]): r for r in occ.to_dicts()}
    check(
        occ.height == len(first) == 72 and len(names) == 24 and set(test) == set(names),
        "expected 24 alphabets in three databases",
    )
    for name, y in zip(names, ys):
        lo = first[name, "human"]["k_first_nullomer"]
        hi = first[name, "uniref50"]["k_half_occupancy"]
        check(
            (test[name]["k_min"], test[name]["k_max"], test[name]["n_ksizes"])
            == (lo, hi, hi - lo + 1),
            f"{name}: k-sizes to test differ from the counts",
        )
        ax.add_patch(
            Rectangle(
                (lo, y - box_mm / 2), hi - lo, box_mm, facecolor=BAND, lw=0, zorder=0.5
            )
        )
        for i, (db, _, ink) in enumerate(databases):
            r, yd = first[name, db], y + (i - 1) * box_mm / 3
            k1, kh = r["k_first_nullomer"], r["k_half_occupancy"]
            check(k1 < kh, f"{name}, {db}: first nullomer is not before half occupancy")
            ax.plot([k1, kh], [yd, yd], color=ink, lw=0.8, zorder=1)
            ax.plot(k1, yd, "o", mfc="white", mec=ink, zorder=2, **circle)
            ax.plot(kh, yd, "o", mfc=ink, mec=ink, zorder=3, **circle)
            for k, dx, ha in ((k1, -2.6, "right"), (kh, 2.6, "left")):
                ax.annotate(str(k), (k, yd), xytext=(dx, 0), textcoords="offset points",
                            ha=ha, va="center_baseline", fontsize=5)  # fmt: skip


def draw(
    t: pl.DataFrame, meta: dict, ds: str, stem: Path, panels: str = "abcde"
) -> None:
    # The header text, the cys2 count and the 5 added rows are Pfam-only.
    check(ds == "pfam", f"draw() is only wired for Pfam, not {ds!r}")
    # The layout's sizes, under the names the drawing code below already uses.
    lay = LAYOUTS[panels]
    W_MM, COLS, ROW_MM, GROUP_GAP_MM, TOP_MM = (
        lay[k] for k in ("w", "cols", "row", "gap", "top")
    )  # noqa: N806
    BAR_MM, KEY_X_MM, KEY_TOP_MM, A_TITLE_MM = (
        lay[k] for k in ("bar", "key_x", "key_top", "a_title")
    )  # noqa: N806
    sf1 = panels == "asck"  # panels a, c, d and e of the new Supplementary Fig. 1
    colours = None
    if sf1:
        colours = ShareColours([float(q) for r in t["class_shares"] for q in r.split()])
    pf.use_style()
    ys, group_labels, block_mm = row_positions(t, ROW_MM, GROUP_GAP_MM)
    h_mm = TOP_MM + block_mm + BOTTOM_MM
    fig = plt.figure(figsize=(W_MM * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)

    def ax_for(key: str):
        x0, w = COLS[key]
        a = fig.add_axes([x0 / W_MM, BOTTOM_MM / h_mm, w / W_MM, block_mm / h_mm])
        a.set_ylim(block_mm, 0)
        a.set_yticks(ys)
        a.set_yticklabels([])
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        return a

    axes = {k: ax_for(k) for k in COLS}
    names = t["alphabet"].to_list()

    # Row labels and size groups, left of a.
    ax_a = axes["a"]
    for y, name in zip(ys, names):
        ax_a.text(
            -1.2 / COLS["a"][1],
            y,
            name,
            transform=ax_a.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6,
        )
    for text, y in group_labels:
        ax_a.text(
            -1.2 / COLS["a"][1],
            y,
            text,
            transform=ax_a.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.5,
            style="italic",
            color=GROUP_INK,
        )

    # Row guides across s, b, d, e (7c): every mark reads back to its label. c has its own.
    for k in set("sbde") & set(panels):
        for y in ys:
            axes[k].axhline(y, color=GUIDE, lw=0.3, zorder=0)

    # a: class shares.
    ax_a.set_xlim(0, 100)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Share of Swiss-Prot residues (%)")
    fig.canvas.draw()
    check_class_shares(t)
    draw_class_boxes(ax_a, t, ys, COLS["a"][1], BAR_MM, colours)

    # s: same-class share expected by chance, mean over all Pfam pairs. Read from the table
    # of sf1_pfam_class_agreement_figure_by_identity.py, not computed here.
    if "s" in panels:
        ax_s = axes["s"]
        chance = dict(
            pl.read_csv(CHANCE)
            .select("alphabet", "mean_chance_percent_all_pairs")
            .iter_rows()
        )
        check(set(chance) == set(names), "chance table: alphabets differ")
        for y, name in zip(ys, names):
            v = chance[name]
            ax_s.plot([v, v], [y - 1.1, y + 1.1], color="black", lw=1.2)
            ax_s.annotate(
                f"{v:.0f}",
                (v, y),
                xytext=(2.4, 0),
                textcoords="offset points",
                va="center_baseline",
                fontsize=5.5,
            )
        ax_s.set_xlim(0, 100)
        ax_s.set_xticks([0, 50, 100])
        ax_s.set_xlabel("Aligned positions (%)")

    # b: chance-match bits per letter (not in Supplementary Fig. 1 since 2026-12-22).
    if "b" in panels:
        ax_b = axes["b"]
        # The human-proteome value sits HUMAN_DY_MM under the row line: in the 2-letter rows the
        # three values lie within 0.3 bits and would otherwise cover one another.
        y_h = [y + HUMAN_DY_MM for y in ys]
        # UniRef50 sits the same distance above the row line: it lies within 0.05 bits of the
        # Swiss-Prot value in every row and would cover it. Read from a saved table, not computed.
        uni = {
            r["alphabet"]: r
            for r in pl.read_csv(UNIREF50_BITS, separator="\t").to_dicts()
        }
        check(
            set(uni) == set(names), "UniRef50 bits: alphabets differ from the table's"
        )
        check(
            # the saved bits are rounded to 5-6 decimals, and so are the shares B was made from
            all(
                abs(uni[n]["B_swissprot"] - b) < 1e-5
                for n, b in zip(names, t["bits_swissprot"])
            ),
            "UniRef50 bits table was made with other Swiss-Prot bits",
        )
        ax_b.scatter(
            [uni[n]["B_uniref50"] for n in names],
            [y - HUMAN_DY_MM for y in ys],
            s=6,
            color=DATABASES[1][2],
            lw=0,
            zorder=3,
        )
        ax_b.hlines(
            ys, t["bits_swissprot"], t["bits_log2_n"], color=JOIN, lw=1.0, zorder=1
        )
        ax_b.hlines(
            y_h,
            t["bits_human_seed_counts"],
            t["bits_swissprot"],
            color=JOIN,
            lw=0.6,
            zorder=1,
        )
        ax_b.scatter(
            t["bits_log2_n"],
            ys,
            s=16,
            facecolor="white",
            edgecolor=REF_GREY,
            lw=0.8,
            zorder=2,
        )
        ax_b.scatter(
            t["bits_swissprot"], ys, s=6, color=DATABASES[0][2], lw=0, zorder=3
        )
        ax_b.scatter(
            t["bits_human_seed_counts"],
            y_h,
            s=9,
            marker="D",
            facecolor=HUMAN,
            edgecolor="white",
            lw=0.3,
            zorder=4,
        )
        ax_b.set_xlim(0, 4.5)
        ax_b.set_xticks([0, 1, 2, 3, 4])
        ax_b.set_xlabel("Chance-match bits")

    # c: k-mer occupancy, one line per database, from the first k with a nullomer (open) to
    # the first k where under half of the possible k-mers appear (filled).
    ax_c = axes["c"]
    occ = pl.read_csv(OCCUPANCY, separator="\t")
    test = {r["alphabet"]: r for r in pl.read_csv(KSIZES, separator="\t").to_dicts()}
    check(set(occ["alphabet"]) == set(test) == set(names), "panel c alphabets differ")
    first = {(r["alphabet"], r["database"]): r for r in occ.to_dicts()}
    if sf1:
        # The guide runs at Swiss-Prot's height, so it stops short of that line's numbers.
        k_per_mm = (lay["k_lim"][1] - lay["k_lim"][0]) / COLS["c"][1]
        pad = 3.4 * k_per_mm
        circle_mm = sum(lay["circle"].values()) * 25.4 / 72  # with its edge
        shortest = min(
            r["k_half_occupancy"] - r["k_first_nullomer"] for r in first.values()
        )
        check(shortest / k_per_mm >= circle_mm, "two circles overlap in panel d")
        for y, name in zip(ys, names):
            sp = first[name, "swissprot"]
            left = min(sp["k_first_nullomer"] - pad, test[name]["k_min"])
            right = max(sp["k_half_occupancy"] + pad, test[name]["k_max"])
            for ends in ((lay["k_lim"][0], left), (right, lay["k_lim"][1])):
                if (
                    ends[1] - ends[0] > k_per_mm
                ):  # under 1 mm it looks like a minus sign
                    ax_c.plot(ends, [y, y], color=GUIDE, lw=0.3, zorder=0)
        draw_databases(
            ax_c,
            ys,
            names,
            [("human", "human", HUMAN), *DATABASES],
            lay["box"],
            lay["circle"],
        )
    else:
        for a, b in zip(ys, ys[1:]):
            if b - a < ROW_MM + 0.01:  # not across the gap between size groups
                ax_c.axhline((a + b) / 2, color=GUIDE, lw=0.3, zorder=0)
        for y, name in zip(ys, names):
            for i, (db, _, colour) in enumerate(DATABASES):
                r, yy = first[name, db], y + (i - (len(DATABASES) - 1) / 2) * DB_DY_MM
                k1, kh = r["k_first_nullomer"], r["k_half_occupancy"]
                ax_c.plot([k1, kh], [yy, yy], color=colour, lw=0.8, zorder=1)
                ax_c.plot(
                    k1, yy, "o", ms=2.6, mfc="white", mec=colour, mew=0.6, zorder=2
                )
                ax_c.plot(
                    kh, yy, "o", ms=2.6, mfc=colour, mec=colour, mew=0.6, zorder=3
                )
                for k, dx, ha in ((k1, -2.4, "right"), (kh, 2.4, "left")):
                    ax_c.annotate(
                        str(k),
                        (k, yy),
                        xytext=(dx, 0),
                        textcoords="offset points",
                        ha=ha,
                        va="center_baseline",
                        fontsize=5,
                    )
            # The k-sizes to test start at the human value, drawn as a diamond below.
            lo = first[name, "human"]["k_first_nullomer"]
            hi = first[name, "uniref50"]["k_half_occupancy"]
            saved = test[name]
            check(
                (saved["k_min"], saved["k_max"], saved["n_ksizes"])
                == (lo, hi, hi - lo + 1),
                f"{name}: k-sizes to test differ from the counts",
            )
            ax_c.text(
                1 + COUNT_X_MM / COLS["c"][1],
                y,
                f"{lo}–{hi}",
                transform=ax_c.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6,
            )
            # Human is not drawn as a line: one diamond at the smallest k to test, level with
            # the UniRef50 line, whose filled circle is the largest k to test.
            ax_c.plot(
                lo,
                y + DB_DY_MM / 2,
                "D",
                ms=2.3,
                mfc=HUMAN,
                mec="white",
                mew=0.3,
                zorder=4,
            )
    if sf1:  # how many k-mer sizes to test, right of the axis
        for y, name in zip(ys, names):
            ax_c.text(
                1 + N_SIZES_COL_MM / COLS["c"][1],
                y,
                str(test[name]["n_ksizes"]),
                transform=ax_c.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6,
            )
    check(
        lay["k_lim"][0] < occ["k_first_nullomer"].min()
        and occ["k_half_occupancy"].max() < lay["k_lim"][1],
        "a k-mer size lies outside the k-mer size axis",
    )
    ax_c.set_xlim(*lay["k_lim"])
    if sf1:
        ax_c.set_xticks(range(5, 36, 5))
    else:
        ax_c.set_xscale("log")
        ax_c.set_xticks([4, 6, 10, 20, 30], ["4", "6", "10", "20", "30"])
    ax_c.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_c.set_xlabel(f"{K}-mer size (residues)" if sf1 else "k (residues per k-mer)")

    # k: the k-mer sizes to test, in bits per k-mer.
    if "k" in panels:
        bits = bits_range.draw_bits(
            axes["k"], ys, names, BAND, HUMAN, DATABASES[1][2], GUIDE, lay["circle"]
        )

    # d: kappa.
    if "d" in panels:
        ax_d = axes["d"]
        kap, klo, khi = (t[f"{ds}_kappa"], t[f"{ds}_kappa_lo"], t[f"{ds}_kappa_hi"])
        ax_d.hlines(ys, klo, khi, color=PURPLE, lw=0.8, zorder=2)
        ax_d.scatter(kap, ys, s=6, color=PURPLE, lw=0, zorder=3)
        ax_d.set_xlim(0, 0.6)
        ax_d.set_xticks([0, 0.2, 0.4, 0.6])
        ax_d.set_xticklabels(["0", "0.2", "0.4", "0.6"])
        ax_d.set_xlabel("Cohen's κ")

    # e: share of pairs with a run >= k*.
    if "e" in panels:
        ax_e = axes["e"]
        sh = 100 * t[f"{ds}_share_reach_kstar"]
        ax_e.hlines(
            ys,
            100 * t[f"{ds}_share_lo"],
            100 * t[f"{ds}_share_hi"],
            color=PURPLE,
            lw=0.8,
            zorder=2,
        )
        ax_e.scatter(sh, ys, s=6, color=PURPLE, lw=0, zorder=3)
        e_max = 8
        for y, k in zip(ys, t["kstar"]):
            ax_e.text(
                -KSTAR_X_MM / COLS["e"][1],
                y,
                str(k),
                transform=ax_e.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6,
            )
        check(
            float((100 * t[f"{ds}_share_hi"]).max()) < e_max - 1.6,
            "panel e axis too short for its intervals and numbers",
        )
        for y, v, hi in zip(ys, sh, 100 * t[f"{ds}_share_hi"]):
            ax_e.text(
                hi + 0.25,
                y,
                f"{v:.1f}",
                va="center",
                ha="left",
                fontsize=5.5,
                color="black",
            )
        ax_e.set_xlim(0, e_max)
        ax_e.set_xticks([0, 2, 4, 6, 8])
        ax_e.set_xlabel("Pairs (%)")

    # Column headers, panel letters.
    n_pairs = t[f"{ds}_n_pairs"][0]
    n_cys2 = t.filter(pl.col("alphabet") == "cys2")["pfam_n_kappa"][0]
    # Each panel's title and key sit above that panel only (Olga, 2026-12-22): the
    # title, then the key, so no mark is explained in another panel.
    titles = {
        "a": "Classes; width = share of\nSwiss-Prot 2026_03 residues",
        "s": "Same class\nby chance",
        "b": "Chance-match\nbits per letter",
        "c": "Possible k-mers that\nappear in each database",
        "d": "Class agreement\nabove chance",
        "e": "Pairs with a\nrun ≥ k*",
    }
    if sf1:
        titles |= {
            "c": f"Possible {K}-mers that appear\nin each database",
            "k": "[title: Olga]",
        }
    n_all = pl.read_csv(PAIR_COUNTS).filter(
        (pl.col("identity_bin") == "all") & (pl.col("alphabet") == "protein20")
    )["n_pairs"]
    check(len(n_all) == 1, f"no single row for all pairs in {PAIR_COUNTS.name}")
    kstar_text = "k*: expect one chance match in Swiss-Prot"
    dot = {"marker": "o", "ms": 2.6, "color": PURPLE}
    interval = {"color": PURPLE, "lw": 0.8}
    keys = {  # panel: (mark or None, text), in reading order
        "a": [
            (
                "blues",
                "one box = one class of residues;\nthe two teals only separate neighbours",
            )
        ],
        "s": [
            (
                {"marker": "|", "ms": 6, "color": "black", "mew": 1.2},
                f"share expected from each pair's class make-up; mean over {n_all[0]:,} Pfam-A "
                "38.2 seed pairs of any identity",
            ),
        ],
        "b": [
            ({"marker": "o", "ms": 2.6, "color": DATABASES[0][2]}, "in Swiss-Prot"),
            (
                {"marker": "o", "ms": 2.6, "color": DATABASES[1][2]},
                "in UniRef50, above its row",
            ),
            (
                {"marker": "D", "ms": 3.2, "mfc": HUMAN, "mec": "white", "mew": 0.3},
                "in human, below its row (— is unavailable)",
            ),
            (
                {"marker": "o", "ms": 4, "mfc": "white", "mec": REF_GREY, "mew": 0.8},
                "log2(n letters): all letters equally common",
            ),
            ({"color": JOIN, "lw": 1.0}, "joins the values of one alphabet"),
        ],
        "c": [
            *[({"color": c, "lw": 1.2}, label) for _, label, c in DATABASES],
            (
                {"marker": "o", "ms": 3, "mfc": "white", "mec": "black", "mew": 0.6},
                "first k with a nullomer, a possible k-mer that never appears",
            ),
            (
                {"marker": "o", "ms": 3, "color": "black"},
                "first k where under half of the possible k-mers appear",
            ),
            (
                {"marker": "D", "ms": 3.2, "mfc": HUMAN, "mec": "white", "mew": 0.3},
                "smallest k to test: first k with a nullomer in human",
            ),
            (None, "largest k to test: the UniRef50 filled circle"),
        ],
        "d": [
            (dot, "mean over pairs"),
            (interval, "95% interval, bootstrap"),
            (None, f"cys2: κ from {n_cys2:,} pairs"),
        ],
        "e": [
            (dot, "share of pairs"),
            (interval, "95% interval, Wilson"),
            (None, "run: same class in a row, with no gap"),
            (None, kstar_text),
        ],
    }
    if sf1:
        keys["c"] = [
            ("databases", ""),
            (
                {"marker": "o", "mfc": "white", "mec": KEY_GREY, **lay["circle"]},
                "first <k>-mer size with 1+ nullomers",
            ),
            (
                {"marker": "o", "color": KEY_GREY, **lay["circle"]},
                "first <k>-mer size with < 50% observed <k>-mers of theoretical limit",
            ),
            (
                {"color": BAND, "lw": 5, "solid_capstyle": "butt"},
                "<k>-mer sizes to test",
            ),
        ]
        keys["k"] = [
            (
                {"marker": "o", "mfc": "white", "mec": HUMAN, **lay["circle"]},
                "first <k> with a nullomer in human",
            ),
            (
                {"marker": "o", "color": DATABASES[1][2], **lay["circle"]},
                "first <k> with < 50% seen in UniRef50",
            ),
            *bits_range.key_entries(
                {"color": BAND, "lw": 5, "solid_capstyle": "butt"},
                bits,
                DATABASES[1][2],
            ),
        ]
        del keys["a"]
        bar_end = colours.draw_key(fig, KEY_X_MM["a"], KEY_TOP_MM["a"], W_MM, h_mm)
        check(bar_end <= TOP_MM - 1.2, "panel a's colour bar runs into the plot")
    keys = {k: v for k, v in keys.items() if k in panels}
    check(ds == "pfam", "the data line names Pfam")

    def text_mm(x, y, text, **kw):  # y from the top of the page
        kw = {"ha": "left", "va": "top", "linespacing": 1.05, **kw}
        return fig.text(x / W_MM, 1 - y / h_mm, text, **kw)

    head_bottom = TOP_MM - 1.2  # one line of column heads ends here
    for k, (x0, _) in COLS.items():
        letter = lay.get("letter", {}).get(k, k)
        text_mm(
            1.0 if k == "a" else x0 - 2.5, 0.8, letter, fontsize=8, fontweight="bold"
        )
        text_mm(x0, A_TITLE_MM if k == "a" else 1.2, titles[k], fontsize=6)
    # Data source of d and e, under their titles, with a rule spanning both columns.
    if "d" in panels:
        draw_pairs_header(fig, text_mm, COLS, W_MM, h_mm, n_pairs)
    for k, entries in keys.items():
        x, y = KEY_X_MM[k], KEY_TOP_MM[k]
        for mark, text in entries:
            mid = (
                y + KEY_LINE_MM / 2
            )  # the mark lines up with the first line of its text
            if mark == "databases":  # three lines side by side
                for x_db, (label, ink) in zip(
                    (x, x + 12.0, x + 28.0),
                    [("human", HUMAN), *[(name, ink) for _, name, ink in DATABASES]],
                ):
                    fig.add_artist(
                        Line2D(
                            [x_db / W_MM, (x_db + 2.6) / W_MM],
                            [1 - mid / h_mm] * 2,
                            color=ink,
                            lw=1.2,
                        )
                    )
                    text_mm(x_db + 3.4, y, label, fontsize=5.5)
            elif mark == "blues":
                for i, colour in enumerate((TEAL_LIGHT, TEAL_DARK)):
                    fig.add_artist(
                        Rectangle(
                            ((x + 1.9 * i) / W_MM, 1 - (mid + 0.9) / h_mm),
                            1.8 / W_MM,
                            1.8 / h_mm,
                            transform=fig.transFigure,
                            facecolor=colour,
                            lw=0,
                        )
                    )
            elif mark is not None:
                xs = [x + 1.3] if "marker" in mark else [x, x + 2.6]
                fig.add_artist(
                    Line2D(
                        [v / W_MM for v in xs],
                        [1 - mid / h_mm] * len(xs),
                        **({"ls": ""} if "marker" in mark else {}),
                        **mark,
                    )
                )
            dx = 0 if mark is None else 4.5 if mark == "blues" else 3.4
            if "\n" not in text:  # the blues entry keeps its own line break
                text = textwrap.fill(text, lay["wrap"][k] - round(dx))
            text_mm(x + dx, y, text.replace("<k>", K), fontsize=5.5)
            y += KEY_LINE_MM * (text.count("\n") + 1) + KEY_GAP_MM
        check(y <= head_bottom, f"panel {k}'s key runs into the plot ({y:.1f} mm)")
    if not sf1:
        text_mm(
            COLS["c"][0] + COLS["c"][1] + COUNT_X_MM,
            head_bottom,
            "k to\ntest",
            ha="right",
            va="bottom",
            fontsize=6,
        )
    text_mm(
        (
            COLS["c"][0] + COLS["c"][1] + N_SIZES_COL_MM
            if sf1
            else COLS["e"][0] - KSTAR_X_MM
        ),
        head_bottom,
        f"# {K}-sizes" if sf1 else "k*",
        ha="right",
        va="bottom",
        fontsize=6,
    )

    if "b" in panels:
        for y, r in zip(ys, t.iter_rows(named=True)):
            if r["bits_human_seed_counts"] is None:
                axes["b"].text(0.18, y + HUMAN_DY_MM, "—", va="center", fontsize=5)
    assert_no_text_collisions(fig)
    save(fig, stem)
    print(f"wrote {stem}.pdf/.png/.svg ({W_MM} x {h_mm:.0f} mm)")


def draw_pairs_header(fig, text_mm, cols, w_mm, h_mm, n_pairs) -> None:
    """Data source of d and e, under their titles, with a rule spanning both columns."""
    x_d, x_end = cols["d"][0], cols["e"][0] + cols["e"][1]
    fig.add_artist(
        Line2D(
            [x_d / w_mm, x_end / w_mm], [1 - 6.1 / h_mm] * 2, color=GROUP_INK, lw=0.4
        )
    )
    text_mm(
        x_d,
        6.5,
        f"Pfam-A 38.2 seed alignments, identity\n>20% to 30%, ≥{MIN_COLS} aligned positions:"
        f"\nn = {n_pairs:,} pairs",
        fontsize=5.5,
        color=GROUP_INK,
    )


def join_letters(svg: str) -> str:
    """Make labels with an italic k editable. Matplotlib writes such a label as one <tspan>
    per letter, grouped by font; this puts the letters in reading order and joins those of
    one style, so the label is a single line of text in Illustrator. Letters at another
    height, such as subscripts, start a new run at their own position.

    Needs matplotlib 3.10 or later: 3.9 writes these labels in another form."""

    def font_px(style: str) -> float:
        return float(re.search(r"([\d.]+)px", style).group(1))

    def one_label(m: re.Match) -> str:
        letters = re.findall(
            r'<tspan x="([-\d.]+)" y="([-\d.]+)" style="([^"]*)">([^<]*)</tspan>',
            m.group(1),
        )
        check(
            len(letters) == m.group(1).count("<tspan"), "a label was not read in full"
        )
        letters.sort(key=lambda r: float(r[0]))
        # Matplotlib rounds a label's height up to a whole point, which lifts the label off
        # its neighbours' line. The largest letters stand on the baseline, so their y is that
        # lift: take it off every letter, or a subscript shifts against the rest.
        lift = float(max(letters, key=lambda r: font_px(r[2]))[1])
        # Plain spaces, so that a search finds the label, and the fonts of the other labels.
        fonts = ", ".join(f"'{f}'" for f in mpl.rcParams["font.sans-serif"])
        fonts += ", sans-serif"
        letters = [
            (
                x,
                f"{float(y) - lift:g}",
                st.replace("'Arial'", fonts),
                c.replace("\xa0", " "),
            )
            for x, y, st, c in letters
        ]
        runs = []
        height = letters[0][1]
        for x, y, style, char in letters:
            at = "" if y == height else f'x="{x}" y="{y}" '
            if runs and not at and runs[-1][0] == style:
                runs[-1][1] += char
            else:
                runs.append([style, char, at])
            height = y
        x, y = letters[0][:2]
        spans = "".join(
            f'<tspan {at}style="{st}">{text}</tspan>' for st, text, at in runs
        )
        return f'<text x="{x}" y="{y}" xml:space="preserve">{spans}</text>'

    label = r"<text>\s*((?:<tspan [^>]*>[^<]*</tspan>\s*)+)</text>"
    check(
        not re.search(label + r"\s*<(?:rect|path)", svg),
        "a label has a drawn line, such as a fraction bar, that would not move with it",
    )
    return re.sub(label, one_label, svg)


def save(fig, stem: Path) -> None:
    """Write stem.pdf, .svg and .png at the drawn size, the PNG with 256 colours
    unless it has a colour bar (scripts/shrink_png leaves those in full colour).

    Not pf.save: the style's savefig.bbox 'tight' crops the canvas (a figure laid out at
    183 mm came out 179.7 mm), pf.save's Path.with_suffix cuts a stem at its last dot
    ('sf1.main' and 'sf1.byid' both became 'sf1.*'), and pf.to_256_colours leaves a PNG
    with over 3,000 colours alone, which anti-aliased lines reach without a colour bar.
    The PNG is quantised the way the repo's pre-commit hook does it (scripts/shrink_png).
    """
    import shrink_png

    check_fonts()
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Same bytes from the same inputs: fixed ids and no date in the SVG and PDF.
    no_date = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": None}
    salt = mpl.rcParams["svg.hashsalt"] or stem.name
    with mpl.rc_context({"savefig.bbox": "standard", "svg.hashsalt": salt}):
        for ext, metadata in no_date.items():
            fig.savefig(stem.parent / f"{stem.name}.{ext}", metadata=metadata)
    svg = stem.parent / f"{stem.name}.svg"
    svg.write_text(join_letters(svg.read_text(encoding="utf-8")), encoding="utf-8")
    png = stem.parent / f"{stem.name}.png"
    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)


def check_fonts() -> None:
    """Stop if a font is missing: matplotlib falls back to another one without a word."""
    for name in ("Arial", MONO):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            raise SystemExit(f"STOP: the font {name} is not installed")


def assert_no_text_collisions(fig) -> None:
    """Every text inside the figure, and no two texts overlapping (7, 7b)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    boxes = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        check(
            bb.x0 >= fb.x0 - 0.5
            and bb.x1 <= fb.x1 + 0.5
            and bb.y0 >= fb.y0 - 0.5
            and bb.y1 <= fb.y1 + 0.5,
            f"text leaves the canvas: {t.get_text()!r}",
        )
        # allow a small overlap on every side: shrink about the centre, not a corner
        # Bbox.expanded scales about the centre (shrunk keeps the lower-left corner)
        boxes.append((t.get_text(), bb.expanded(0.97, 0.80)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                raise SystemExit(
                    f"STOP: text overlaps: {boxes[i][0]!r} and {boxes[j][0]!r}"
                )


# Static tables in kmerseek's alphabets.rs that are built from residue strings, not from
# a _CLUSTERS constant, and the alphabet name each one is.
RS_STATICS = {
    "LEHNINGER_HP": "hp_lehninger2",
    "THOMAS_DILL_HP": "hp_thomas_dill2",
    "KYTE_DOOLITTLE_HP": "hp_kyte_doolittle2",
    "THOMAS_DILL_NO_C_HP": "hp_thomas_dill_no_c2",
    "LEHNINGER_C_NONPOLAR_HP": "hp_lehninger_c_nonpolar2",
    "LEHNINGER_HPC": "hp_lehninger_hpc3",
    "PBOTC_1ST_ED_HP": "hp_pbotc_1st_ed2",
    "PBOTC_1ST_ED_HPC": "hp_pbotc_1st_ed_hpc3",
    "CYS2": "cys2",
}


def source_classes(source: str) -> dict[str, list[str]]:
    """Every alphabet's residue classes, read from the alphabets.rs snapshot.

    _CLUSTERS constants, plus the statics built by build_hp, build_hpc and
    build_two_class. protein20 is the 20 residues; dayhoff6 is encoded by sourmash and
    is not in alphabets.rs, so it is absent here.
    """
    classes = {
        name.lower(): re.findall(r'"([A-Z]+)"', body)
        for name, body in re.findall(
            r"const (\w+)_CLUSTERS: &\[&str\] =\s*&\[(.*?)\];", source, re.S
        )
    }
    for static, name in RS_STATICS.items():
        m = re.search(
            rf"static {static}: .*?LazyLock::new\(\|\| build_\w+\((.*?)\)\);",
            source,
            re.S,
        )
        check(m is not None, f"static {static} not found in alphabets.rs")
        classes[name] = re.findall(r'b"([A-Z]+)"', m.group(1))
    classes["protein20"] = list(STANDARD)
    return classes


# Residues in the QfO 2020_04 human proteome FASTA that notebook 250 indexed (notebook
# 274, commit b42dae82): N for the k at which about 100 human proteins share a seed.
N_HUMAN = 11_395_293


def predicted_k100(bits_swissprot: float) -> int:
    """Shortest k with at most 100 chance seed matches in the human proteome, predicted
    from Swiss-Prot bits: ceil((log2 N_human - log2 100) / B) (notebook 274)."""
    return math.ceil((math.log2(N_HUMAN) - math.log2(100)) / bits_swissprot)


def updated_table():
    """Reuse the 19 saved rows; compute the 5 added alphabets on the same pairs."""
    old = pl.read_csv(REPO / "tables/suppfig1_19_values.csv")
    source = (REPO / "tables/suppfig1_alphabets_source.rs").read_text()
    classes = source_classes(source)
    names = [
        "massspec18",
        "aro_hyd_chg_pol4",
        "aro_hyd_arg_chg_pol5",
        "hp_pbotc_1st_ed_hpc3",
        "cys2",
    ]
    listed = re.search(
        r"pub fn to_moltype.*?match self \{(.*?)\n        \}", source, re.S
    ).group(1)
    supported = set(re.findall(r'=> "([a-z0-9_]+)"', listed))
    check(
        supported == set(old["alphabet"]) | set(names),
        "the figure's alphabets differ from kmerseek's to_moltype list",
    )
    for row in old.iter_rows(named=True):
        cl = row["classes"].split()
        check(sorted("".join(cl)) == sorted(STANDARD), f"{row['alphabet']} coverage")
        if row["alphabet"] == "dayhoff6":  # sourmash's, not in alphabets.rs
            continue
        check(
            {frozenset(c) for c in cl}
            == {frozenset(c) for c in classes[row["alphabet"]]},
            f"{row['alphabet']}: saved classes differ from alphabets.rs",
        )
    counts = dict(pl.read_csv(SWISSPROT_COUNTS).iter_rows())
    total = sum(counts.values())
    pairs = pl.read_parquet(
        PFAM_PAIRS.with_name("230_pfam_seed_pair_alignments.parquet")
    ).filter((pl.col("seqid_ali") > 0.2) & (pl.col("seqid_ali") <= 0.3))
    for name in names:
        check(sorted("".join(classes[name])) == sorted(STANDARD), f"{name} coverage")
        hc.TABLES[name] = hc._table(classes[name])
        hc.SIZES[name] = len(classes[name])
    stats = {name: [] for name in names + ["protein20"]}
    for q, t in pairs.select("qaln", "taln").iter_rows():
        for row in hc.pair_stats(q, t, alphabets=list(stats), n_shuffle=1):
            if row["n_cols"] >= MIN_COLS:
                stats[row["alphabet"]].append(row)
    original = old.filter(pl.col("alphabet") == "protein20").row(0, named=True)
    check(
        len(stats["protein20"]) == original["pfam_n_pairs"], "pair denominator differs"
    )
    check(
        sum(r["longest_run"] >= original["kstar"] for r in stats["protein20"])
        == original["pfam_n_reach_kstar"],
        "protein20 reach differs",
    )
    check(
        abs(np.mean([r["kappa"] for r in stats["protein20"]]) - original["pfam_kappa"])
        < 1e-5,
        "protein20 kappa differs",
    )
    check(
        all(
            predicted_k100(r["bits_swissprot"]) == r["k100_predicted"]
            for r in old.iter_rows(named=True)
        ),
        "predicted_k100 does not reproduce the 19 saved predicted k",
    )
    rows = old.to_dicts()
    for name in names:
        cl = classes[name]
        shares = [sum(counts[r] for r in c) / total for c in cl]
        s2 = sum(q * q for q in shares)
        bits = -math.log2(s2)
        kstar = math.ceil(math.log2(total) / bits)
        rr = stats[name]
        n = len(rr)
        hits = sum(r["longest_run"] >= kstar for r in rr)
        k100_pred = predicted_k100(bits)
        hits_m1 = sum(r["longest_run"] >= kstar - 1 for r in rr)
        lo, hi = wilson(hits, n)
        values = np.array([r["kappa"] for r in rr])
        mean, kl, kh = hc.bootstrap_mean_ci(values)
        row = dict.fromkeys(old.columns)
        row.update(
            alphabet=name,
            n_letters=len(cl),
            classes=" ".join(cl),
            class_shares=" ".join(f"{q:.6f}" for q in shares),
            sum_sq_shares=s2,
            bits_log2_n=math.log2(len(cl)),
            bits_swissprot=bits,
            kstar_exact=math.log2(total) / bits,
            kstar=kstar,
            k100_predicted=k100_pred,
            pfam_n_pairs=n,
            pfam_n_reach_kstar=hits,
            pfam_share_reach_kstar=hits / n,
            pfam_share_reach_kstar_minus1=hits_m1 / n,
            pfam_share_lo=lo,
            pfam_share_hi=hi,
            # pairs with a defined kappa; for the 19 saved rows this is every pair
            # (checked in sf1_pfam_class_agreement.py summarise)
            pfam_n_kappa=int(np.isfinite(values).sum()),
            pfam_kappa=mean,
            pfam_kappa_lo=kl,
            pfam_kappa_hi=kh,
        )
        rows.append(row)
        print(
            name,
            "pairs",
            n,
            "finite kappa",
            row["pfam_n_kappa"],
            "k*",
            kstar,
            "reach",
            hits,
            flush=True,
        )
    result = pl.DataFrame(rows, schema=old.schema)
    check(
        result.height == 24 and result["alphabet"].n_unique() == 24,
        "expected 24 distinct alphabets",
    )
    result.write_csv(REPO / "tables/suppfig1_24_values.csv")
    return order_rows(result), {"n_res": total}


if __name__ == "__main__":
    if sys.argv[1:] == ["--sf1"]:
        # Panels a, c, d and e of the new Supplementary Fig. 1. a, c and d come from saved tables,
        # which are not rewritten. e is worked out again from UniRef50's residue counts
        # (plot_suppfig1_bits_range.py), and that script alone writes e's table.
        saved = order_rows(pl.read_csv(REPO / "tables/suppfig1_24_values.csv"))
        draw(saved, {}, "pfam", FIG / "suppfig1_acde", panels="asck")
    elif sys.argv[1:]:
        raise SystemExit(f"STOP: unknown arguments {sys.argv[1:]}; use --sf1 or none")
    else:
        t, meta = updated_table()
        draw(t, meta, "pfam", FIG / "suppfig1_24_alphabets")
