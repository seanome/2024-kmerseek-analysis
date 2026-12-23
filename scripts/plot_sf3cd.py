#!/usr/bin/env python3
"""SF3c (seed lengths) and SF3d (runs) for all 24 amino-acid alphabets.

Carried over from panels c and e of `draw` in scripts/plot_suppfig1_24.py at 3f400df,
with these changes: old e is now d; old a, b and d are not drawn; rows follow the SF3
order (cys2 first in "2–3 letters"); the legend holds only the marks drawn here.

Reads tables/suppfig1_24_values.csv only and recomputes nothing. k* is the csv's
Swiss-Prot value (decision D7, 2026-12-19: keep Swiss-Prot).
The k-sizes to test in panel c follow an earlier rule. The current ones are in
tables/ksizes_to_test_24_alphabets.tsv and are drawn in Supplementary Fig. 1d.
Writes figures/sf3cd_seed_lengths_runs.{pdf,png,svg} and
figures/sf3cd_seed_lengths_runs_values.tsv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf

VALUES = REPO / "tables/suppfig1_24_values.csv"
STEM = REPO / "figures/sf3cd_seed_lengths_runs"
DS = "pfam"

SIZE_GROUPS = [
    ("20 letters", 20, 20),
    ("12–18 letters", 12, 18),
    ("4–8 letters", 4, 8),
    ("2–3 letters", 2, 3),
]

# Colours as in plot_suppfig1_24.py: purple = measured, coral = k*.
PURPLE = "#7B3294"
CORAL = "#F07A5A"
GUIDE = "#E6E6E6"
CELL_GREY = "#D9D9D9"  # one square per k-size to test
PRED_GREY = "#595959"  # a seed length predicted from Swiss-Prot chance-match bits
GROUP_INK = "#595959"

# Layout, mm at printed size.
W_MM = 183.0  # two-column width (Nature Biotechnology: 89 or 183 mm)
COLS = {"c": (30.0, 62.0), "d": (112.0, 64.0)}  # left edge, width
COUNT_X_MM = 4.0  # the "# k-sizes" column, this far right of panel c
ROW_MM = 4.2
GROUP_GAP_MM = 4.2
TOP_MM = 42.0  # legend, data source and column headers
BOTTOM_MM = 9.0  # x axes
E_MAX = 8  # x-axis end of panel d, in %


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP, figure not drawn: " + msg)


def order_rows(t: pl.DataFrame) -> pl.DataFrame:
    """Size groups top to bottom; more letters first, ties alphabetical; except that
    in "2–3 letters" cys2 comes first, then the three-letter and two-letter hp_*."""
    group = pl.lit(None, dtype=pl.Int64)
    for i, (_, lo, hi) in enumerate(SIZE_GROUPS):
        group = pl.when(pl.col("n_letters").is_between(lo, hi)).then(i).otherwise(group)
    cys_first = (pl.col("alphabet") != "cys2").cast(pl.Int64).alias("cys_first")
    return (
        t.with_columns(group.alias("size_group"), cys_first)
        .sort(
            ["size_group", "cys_first", "n_letters", "alphabet"],
            descending=[False, False, True, False],
        )
        .drop("cys_first")
    )


def row_positions(
    t: pl.DataFrame,
) -> tuple[list[float], list[tuple[str, float]], float]:
    """y (mm from the top of the row block) of each row's centre, and of each group label."""
    ys, labels, y, prev = [], [], 0.0, None
    for g in t["size_group"].to_list():
        if g != prev:
            y += GROUP_GAP_MM
            labels.append((SIZE_GROUPS[g][0], y - GROUP_GAP_MM / 2))
            prev = g
        ys.append(y + ROW_MM / 2)
        y += ROW_MM
    return ys, labels, y


def assert_no_text_collisions(fig) -> None:
    """Every text inside the figure, and no two texts overlapping."""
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
        # Shrink about the centre (Bbox.shrunk keeps the lower-left corner fixed).
        boxes.append((t.get_text(), bb.expanded(0.97, 0.80)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                raise SystemExit(
                    f"STOP: text overlaps: {boxes[i][0]!r} and {boxes[j][0]!r}"
                )


def draw(t: pl.DataFrame) -> None:
    pf.use_style()
    ys, group_labels, block_mm = row_positions(t)
    h_mm = TOP_MM + block_mm + BOTTOM_MM
    check(h_mm <= pf.MAX_HEIGHT_MM, f"figure is {h_mm:.0f} mm tall")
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

    ax_c, ax_d = ax_for("c"), ax_for("d")
    names = t["alphabet"].to_list()

    # Row labels and size groups, left of c.
    for y, name in zip(ys, names):
        ax_c.text(
            -1.2 / COLS["c"][1],
            y,
            name,
            transform=ax_c.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6,
        )
    for text, y in group_labels:
        ax_c.text(
            -1.2 / COLS["c"][1],
            y,
            text,
            transform=ax_c.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.5,
            style="italic",
            color=GROUP_INK,
        )
    for y in ys:
        ax_d.axhline(y, color=GUIDE, lw=0.3, zorder=0)

    # c: the k-sizes to test, k_min to k_max, with the four seed lengths that set them.
    # Where two coincide, the open mark is drawn larger behind the filled one.
    for y, lo, hi in zip(ys, t["k_min"], t["k_max"]):
        for k in range(lo, hi + 1) if lo is not None and hi is not None else []:
            ax_c.add_patch(
                Rectangle(
                    (k - 0.42, y - 0.75), 0.84, 1.5, facecolor=CELL_GREY, lw=0, zorder=1
                )
            )
    ax_c.scatter(
        t["k100_predicted"],
        ys,
        s=20,
        marker="D",
        facecolor="white",
        edgecolor=PRED_GREY,
        lw=0.7,
        zorder=2,
    )
    ax_c.scatter(
        t["k100_measured"],
        ys,
        s=8,
        marker="D",
        facecolor=PURPLE,
        edgecolor="white",
        lw=0.3,
        zorder=3,
    )
    ax_c.scatter(
        t["k_max"], ys, s=18, facecolor="white", edgecolor=CORAL, lw=0.9, zorder=2
    )
    kstar_pts = ax_c.scatter(t["kstar"], ys, s=8, color=CORAL, lw=0, zorder=3)
    drawn = [round(x) for x, _ in kstar_pts.get_offsets()]
    check(drawn == t["kstar"].to_list(), "a drawn k* differs from the csv")
    for y, n in zip(ys, t["n_ksizes"]):
        ax_c.text(
            1 + COUNT_X_MM / COLS["c"][1],
            y,
            str(n) if n is not None else "—",
            transform=ax_c.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6,
        )
    ax_c.set_xscale("log")
    ax_c.set_xlim(4, 1000)
    ax_c.set_xticks([5, 20, 100, 700], ["5", "20", "100", "700"])
    ax_c.set_xlabel("Seed length k (residues)")

    # d: share of pairs with a run >= k*.
    sh = 100 * t[f"{DS}_share_reach_kstar"]
    lo, hi = 100 * t[f"{DS}_share_lo"], 100 * t[f"{DS}_share_hi"]
    ax_d.hlines(ys, lo, hi, color=PURPLE, lw=0.8, zorder=2)
    ax_d.scatter(sh, ys, s=6, color=PURPLE, lw=0, zorder=3, clip_on=False)
    check(float(hi.max()) < E_MAX - 1.6, "panel d axis too short")
    for y, v, h in zip(ys, sh, hi):
        ax_d.text(
            h + 0.25, y, f"{v:.1f}", va="center", ha="left", fontsize=5.5, color="black"
        )
    ax_d.set_xlim(0, E_MAX)
    ax_d.set_xticks([0, 2, 4, 6, 8])
    ax_d.set_xlabel("Pairs with a run ≥ k* (%)")

    # Column headers and panel letters (8 pt bold).
    n_pairs = t[f"{DS}_n_pairs"].unique().to_list()
    check(len(n_pairs) == 1, "pair counts differ between alphabets")
    headers = {
        "c": "Seed lengths to test, earlier rule:\nk min to k max",
        "d": "Pairs with a run ≥ k*\nrun length threshold k* differs by row",
    }
    y_head = (BOTTOM_MM + block_mm + 1.2) / h_mm
    y_letter = (BOTTOM_MM + block_mm + 6.6) / h_mm
    for k, (x0, _) in COLS.items():
        fig.text(
            x0 / W_MM,
            y_head,
            headers[k],
            ha="left",
            va="bottom",
            fontsize=6,
            linespacing=1.1,
        )
        fig.text(
            (x0 - 2.5) / W_MM,
            y_letter,
            k,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    fig.text(
        (COLS["c"][0] + COLS["c"][1] + COUNT_X_MM) / W_MM,
        y_head,
        "#\nk-sizes",
        ha="right",
        va="bottom",
        fontsize=6,
        linespacing=1.1,
    )
    # Data source for d, above its panel letter, with a rule over the panel.
    y_src = (BOTTOM_MM + block_mm + 11.0) / h_mm
    x_d, x_d_end = COLS["d"][0] / W_MM, (COLS["d"][0] + COLS["d"][1]) / W_MM
    fig.add_artist(
        Line2D([x_d, x_d_end], [y_src - 0.5 / h_mm] * 2, color=GROUP_INK, lw=0.4)
    )
    fig.text(
        x_d,
        y_src,
        f"Pfam-A 38.2 seed alignments\nmore than 20% and at most 30% identity\n"
        f"n = {n_pairs[0]:,} pairs",
        fontsize=6,
        ha="left",
        va="bottom",
        color=GROUP_INK,
        linespacing=1.1,
    )

    # Legend, above everything (read before the marks): only the marks drawn here.
    def mark(**kw):
        return Line2D([], [], ls="", **kw)

    handles = [
        (
            Patch(facecolor=CELL_GREY),
            (
                "one square per k-size to test, k min (the lower diamond) to k max;"
                " # k-sizes counts them (c)"
            ),
        ),
        (
            mark(marker="D", ms=3.2, mfc=PURPLE, mec="white", mew=0.3),
            (
                "measured in the human proteome: k at which a seed is shared by"
                " about 100 proteins (c)"
            ),
        ),
        (
            mark(marker="D", ms=3.6, mfc="white", mec=PRED_GREY, mew=0.7),
            "the same k, predicted from Swiss-Prot chance-match bits (c)",
        ),
        (
            mark(marker="o", ms=2.6, color=CORAL),
            "k*: one chance match expected in Swiss-Prot (c)",
        ),
        (
            mark(marker="o", ms=3.6, mfc="white", mec=CORAL, mew=0.9),
            (
                "k max: the same, with chance-match bits measured in the"
                " human proteome (c)"
            ),
        ),
        (mark(marker="o", ms=2.6, color=PURPLE), "measured: aligned pairs (d)"),
        (
            Line2D([], [], color=PURPLE, lw=0.8),
            "95% interval: Wilson (d); — = unavailable",
        ),
        (mark(), "run (d): aligned columns in a row, no gap, same class in both"),
    ]
    fig.legend(
        [h for h, _ in handles],
        [lab for _, lab in handles],
        loc="upper left",
        ncol=1,
        bbox_to_anchor=(1.0 / W_MM, 1 - 0.6 / h_mm),
        frameon=False,
        fontsize=6,
        handlelength=1.4,
        borderaxespad=0,
        labelspacing=0.35,
    )

    assert_no_text_collisions(fig)
    # savefig.bbox "tight" in the style would crop the page below 183 mm; keep the laid-out size.
    os.environ["SOURCE_DATE_EPOCH"] = "0"  # no date in the files
    with mpl.rc_context({"savefig.bbox": None, "svg.hashsalt": STEM.name}):
        pf.save(fig, STEM, formats=("pdf", "svg", "png"))
    print(f"wrote {STEM.relative_to(REPO)}.pdf/.png/.svg ({W_MM} x {h_mm:.0f} mm)")


def main() -> None:
    t = order_rows(pl.read_csv(VALUES))
    check(t.height == 24 and t["alphabet"].n_unique() == 24, "expected 24 alphabets")
    names = t["alphabet"].to_list()
    print("drawn order:", ", ".join(names))
    check(all(n.startswith("hp_") for n in names[-8:]), "last eight rows are not hp_*")
    cols = [
        "alphabet",
        "n_letters",
        "k_min",
        "k_max",
        "n_ksizes",
        "k100_measured",
        "k100_predicted",
        "kstar",
        f"{DS}_n_pairs",
        f"{DS}_n_reach_kstar",
        f"{DS}_share_reach_kstar",
        f"{DS}_share_lo",
        f"{DS}_share_hi",
    ]
    t.select(pl.int_range(1, t.height + 1).alias("row"), *cols).write_csv(
        STEM.parent / (STEM.name + "_values.tsv"), separator="\t"
    )
    draw(t)


if __name__ == "__main__":
    main()
