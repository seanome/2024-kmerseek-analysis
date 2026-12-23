"""SF1 panel: share of aligned Pfam seed positions in the same class, observed and by chance.

Drawn from tables/sf1_pfam_class_agreement.csv by scripts/sf1_pfam_class_agreement.py
figure. Row order, size groups, colours and the text-overlap check are those of
scripts/plot_suppfig1_24.py, so the rows line up with the five-panel figure.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # same size on every machine (see plot_suppfig1_24.py)
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_suppfig1_24 as s1
import pubfig as pf

W_MM = pf.ONE_COLUMN_MM
X0_MM, PLOT_W_MM = 36.0, 33.0  # plot area left edge and width
KAPPA_X0_MM, KAPPA_W_MM = 72.0, 11.0  # kappa bars: left edge, width of kappa = 1
TOP_MM, BOTTOM_MM = 27.0, 9.0  # top: 4-entry legend, then a 4-line header
KAPPA_INK = (
    s1.PURPLE
)  # kappa bars: measured on aligned pairs, as in panel d of the older figures/SuppFig1.pdf
CHANCE_INK = "#4D4D4D"  # chance: a vertical tick


def check_inputs(main: pl.DataFrame, by_id: pl.DataFrame) -> None:
    """Stop before any figure is written if a table is not the full, expected shape."""
    s1.check(main.height == 24 and main["alphabet"].n_unique() == 24, "main: 24 rows")
    s1.check(
        by_id.height == 11 * 24 and by_id["identity_bin"].n_unique() == 11,
        f"by-identity table: expected 10 bins + all for 24 alphabets, got {by_id.height}",
    )
    s1.check(by_id["mean_identity"].null_count() == 0, "mean_identity missing")
    for t, name in [(main, "main"), (by_id, "by-identity")]:
        k = t["kappa"]
        s1.check(k.null_count() == 0 and not k.is_nan().any(), f"{name}: kappa missing")


def check_captions(main: pl.DataFrame, by_id: pl.DataFrame) -> None:
    """Stop if a number the caption quotes is not what the tables give.

    The captions are written by hand; this recomputes each number they quote and
    checks the caption holds it, so a rerun on new data cannot leave them stale.
    """
    sup = (s1.REPO / "figures/suppfig1_24_alphabets_caption.md").read_text()
    values = pl.read_csv(s1.REPO / "tables/suppfig1_24_values.csv")
    counts = pl.read_csv(s1.SWISSPROT_COUNTS)["count"].sum()

    def row(t, name, b=None):
        if b is not None:
            t = t.filter(pl.col("identity_bin") == b)
        return t.filter(pl.col("alphabet") == name).row(0, named=True)

    p20_all, c_all = row(by_id, "protein20", "all"), row(by_id, "cys2", "all")
    c_claim = row(main, "cys2")
    p20_bins = by_id.filter(
        pl.col("alphabet") == "protein20", pl.col("identity_bin") != "all"
    ).sort("mean_identity")["n_pairs"]
    hp = [a for a in by_id["alphabet"].unique().to_list() if a.startswith("hp_")]
    comp = by_id.filter(pl.col("alphabet").is_in(hp + ["protein20"]))
    w_pair = (comp["kappa_hi"] - comp["kappa_lo"]).max()
    w_fam = (comp["kappa_family_hi"] - comp["kappa_family_lo"]).max()
    # every HP interval above protein20's in every bin, both resampling methods
    for b in by_id["identity_bin"].unique():
        g = by_id.filter(pl.col("identity_bin") == b)
        p = g.filter(pl.col("alphabet") == "protein20").row(0, named=True)
        h = g.filter(pl.col("alphabet").is_in(hp))
        s1.check(
            h["kappa_lo"].min() > p["kappa_hi"]
            and h["kappa_family_lo"].min() > p["kappa_family_hi"],
            f"an HP interval overlaps protein20's in bin {b}: caption claim fails",
        )
    # kappa from the mean tick and dot vs the bar, every alphabet but cys2
    other = by_id.filter(pl.col("alphabet") != "cys2")
    gap = (
        (
            (other["observed_agreement"] - other["chance_agreement"])
            / (1 - other["chance_agreement"])
            - other["kappa"]
        )
        .abs()
        .max()
    )
    s1.check(gap <= 0.004, f"tick/dot kappa differs from the bar by {gap:.4f} > 0.004")
    kstar_cys2 = int(values.filter(pl.col("alphabet") == "cys2")["kstar"][0])
    want = {
        "suppfig1_24_alphabets_caption.md": (
            sup,
            [
                f"{counts:,}",
                f"cys2: 8 to 18 against {kstar_cys2})",
                f"{c_claim['n_pairs']:,} pairs",
                f"{c_claim['n_pairs'] - c_claim['n_kappa_defined']:,} pairs",
                f"remaining {c_claim['n_kappa_defined']:,} pairs",
                f"all {p20_all['n_pairs']:,}",
                f"{p20_bins[0]:,} pairs at 10%",
                f"{p20_bins[8]:,} above 80%",
                f"{p20_bins[9]:,} above 90%",
                f"{c_all['n_kappa_defined']:,} of {p20_all['n_pairs']:,}",
                f"{c_all['n_kappa_zero']:,} of these",
                f"{c_all['n_kappa_defined'] - c_all['n_kappa_zero']:,} pairs where both",
                f"is {c_all['kappa_nonzero']:.2f}",
                f"({c_claim['kappa_nonzero']:.2f} in the bin above 20% and at most 30%",
                f"{c_claim['kappa']:.2f} for all {c_claim['n_kappa_defined']:,}",
                # both are upper bounds, so round the widest interval up, not to nearest
                (
                    f"at most {math.ceil(w_fam * 1000) / 1000:.3f} wide, "
                    f"against at most {math.ceil(w_pair * 1000) / 1000:.3f}"
                ),
            ],
        ),
    }
    for name, (text, needed) in want.items():
        missing = [x for x in needed if x not in text]
        s1.check(not missing, f"{name} does not say {missing}: update the caption")


def draw(table: pl.DataFrame, stem: Path) -> None:
    t = s1.order_rows(table)
    s1.check(t.height == 24, f"expected 24 rows, got {t.height}")
    pf.use_style()
    ys, group_labels, block_mm = s1.row_positions(t)
    h_mm = TOP_MM + block_mm + BOTTOM_MM
    fig = plt.figure(figsize=(W_MM * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)
    ax = fig.add_axes(
        [X0_MM / W_MM, BOTTOM_MM / h_mm, PLOT_W_MM / W_MM, block_mm / h_mm]
    )
    ax.set_ylim(block_mm, 0)
    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for y in ys:
        ax.axhline(y, color=s1.GUIDE, lw=0.3, zorder=0)

    lab = ax.get_yaxis_transform()
    for y, name in zip(ys, t["alphabet"]):
        ax.text(
            -1.2 / PLOT_W_MM,
            y,
            name,
            transform=lab,
            ha="right",
            va="center",
            fontsize=6,
        )
    for text, y in group_labels:
        ax.text(
            -1.2 / PLOT_W_MM,
            y,
            text,
            transform=lab,
            ha="right",
            va="center",
            fontsize=5.5,
            style="italic",
            color=s1.GROUP_INK,
        )

    obs = 100 * t["observed_agreement"]
    exp = 100 * t["chance_agreement"]
    ax.hlines(ys, exp, obs, color=s1.JOIN, lw=1.0, zorder=1)
    ax.scatter(exp, ys, s=22, marker="|", color=CHANCE_INK, lw=0.9, zorder=2)
    ax.scatter(obs, ys, s=8, color=s1.PURPLE, lw=0, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Aligned positions, same class (%)")

    # kappa as a bar, with its value at the bar end
    kax = fig.add_axes(
        [KAPPA_X0_MM / W_MM, BOTTOM_MM / h_mm, KAPPA_W_MM / W_MM, block_mm / h_mm]
    )
    kax.set_ylim(block_mm, 0)
    kax.set_xlim(0, 1)
    kax.set_yticks([])
    kax.spines["left"].set_visible(False)
    kax.set_xticks([0, 1], labels=["", ""])
    kax.set_xlabel("κ")
    kappa = t["kappa"].to_list()
    s1.check(min(kappa) >= 0, "negative mean kappa")
    kax.barh(ys, kappa, height=0.62 * s1.ROW_MM, color=KAPPA_INK, lw=0)
    for y, k in zip(ys, kappa):
        kax.text(
            k + 0.04, y, f"{k:.2f}", ha="left", va="center", fontsize=5.5, clip_on=False
        )
    y_head = (BOTTOM_MM + block_mm + 0.8) / h_mm

    n_pairs = int(t.filter(pl.col("alphabet") == "protein20")["n_pairs"][0])
    cys2 = t.filter(pl.col("alphabet") == "cys2").row(0, named=True)
    fig.text(
        X0_MM / W_MM,
        y_head,
        f"Pfam-A 38.2 seed pairs, ≥{s1.MIN_COLS} aligned positions,\n"
        f"20–30% identity, n = {n_pairs:,}\n"
        f"cys2: {cys2['n_kappa_defined']:,} pairs with a cysteine; κ = 0\n"
        f"in the {cys2['n_kappa_zero']:,} with one in one sequence only",
        ha="left",
        va="bottom",
        fontsize=6,
        color=s1.GROUP_INK,
    )

    handles = [
        (
            Line2D([], [], ls="", marker="|", ms=4.5, color=CHANCE_INK, mew=0.9),
            "expected by chance, from each pair's class make-up",
        ),
        (
            Line2D([], [], ls="", marker="o", ms=2.6, color=s1.PURPLE),
            "observed in the alignment",
        ),
        (Line2D([], [], color=s1.JOIN, lw=1.0), "grey line: joins chance to observed"),
        (
            Patch(color=KAPPA_INK, lw=0),
            "κ, mean over pairs: 0 = agreement expected by chance,\n1 = every aligned position in the same class",
        ),
    ]
    fig.legend(
        [h for h, _ in handles],
        [l for _, l in handles],
        loc="upper left",
        bbox_to_anchor=(1.0 / W_MM, 1 - 0.6 / h_mm),
        frameon=False,
        fontsize=6,
        handlelength=1.4,
        borderaxespad=0,
        ncol=1,
    )
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.png/.svg ({W_MM} x {h_mm:.0f} mm)")


# ---------------------------------------------------------------------------
# The same panel, once per 10-point identity bin, plus all pairs
# ---------------------------------------------------------------------------
GRID_COLS = 6
GRID_W_MM = pf.TWO_COLUMN_MM
GRID_LABEL_MM = 27.0  # alphabet names, left of the first column only
GRID_PANEL_MM = 26.0  # one panel: agreement plot, then the kappa bars
GRID_PLOT_MM = 13.0
GRID_KAPPA_X_MM = 14.6  # kappa bars start this far right of the panel's left edge
GRID_KAPPA_MM = 7.0  # width of kappa = 1
GRID_SCALE = 0.5  # row pitch relative to the one-panel figure
GRID_HEAD_MM = 5.5  # panel title above each block
GRID_AXIS_MM = 7.5  # x axis below each block


def bin_title(label: str) -> str:
    """'(0.2, 0.3]' -> 'identity >20% to 30%'; 'all' -> 'all identities'."""
    if label == "all":
        return "all identities"
    lo, hi = (s.strip(" ()[]") for s in label.split(","))
    lo_s = "0" if lo == "-inf" else f"{round(100 * float(lo))}"
    hi_s = "100" if hi == "inf" else f"{round(100 * float(hi))}"
    return f"identity >{lo_s}% to {hi_s}%" if lo != "-inf" else f"identity ≤{hi_s}%"


# One panel per identity bin, 7.2 inches wide, no panel letter (2026-12-22). It is not in
# Supplementary Fig. 2, which sf1_pfam_class_agreement_figure_by_identity.py draws.
NO_LETTER_W_MM, NO_LETTER_LABEL_MM = 7.2 * 25.4, 26.88
# smaller than the table's gap: with the "control" group the page would pass 170 mm
GRID_GROUP_GAP_MM = 3.3


def draw_by_identity(
    by_id: pl.DataFrame, main: pl.DataFrame, stem: Path, letter: str | None = "f"
) -> None:
    grid_w, grid_label = GRID_W_MM, GRID_LABEL_MM
    if letter is None:
        grid_w, grid_label = NO_LETTER_W_MM, NO_LETTER_LABEL_MM
    letters = main.select("alphabet", "n_letters")
    t_all = by_id.join(letters, on="alphabet", how="left")
    s1.check(t_all["n_letters"].null_count() == 0, "alphabet missing from main table")
    bins = [
        b
        for b in t_all["identity_bin"].unique(maintain_order=True).to_list()
        if b != "all"
    ]
    bins = sorted(
        bins, key=lambda b: float(b.split(",")[0].strip("( ").replace("-inf", "-1"))
    )
    bins.append("all")
    s1.check(len(bins) == 11, f"expected 10 bins + all, got {len(bins)}")

    pf.use_style()
    ref = s1.order_rows(t_all.filter(pl.col("identity_bin") == "all"))
    ys0, groups0, block0 = s1.row_positions(ref, s1.ROW_MM, GRID_GROUP_GAP_MM)
    ys = [y * GRID_SCALE for y in ys0]
    group_labels = [(g, y * GRID_SCALE) for g, y in groups0]
    block_mm = block0 * GRID_SCALE
    row_pitch = s1.ROW_MM * GRID_SCALE
    cell_h = GRID_HEAD_MM + block_mm + GRID_AXIS_MM
    legend_mm = 11.0
    h_mm = legend_mm + 2 * cell_h
    s1.check(h_mm <= 170, f"figure {h_mm:.0f} mm tall, limit 170")
    fig = plt.figure(figsize=(grid_w * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)

    for i, b in enumerate(bins):
        row, col = divmod(i, GRID_COLS)
        t = s1.order_rows(t_all.filter(pl.col("identity_bin") == b))
        s1.check(t["alphabet"].to_list() == ref["alphabet"].to_list(), f"row order {b}")
        x0 = grid_label + col * GRID_PANEL_MM
        y_bottom = h_mm - legend_mm - (row + 1) * cell_h + GRID_AXIS_MM
        ax = fig.add_axes(
            [x0 / grid_w, y_bottom / h_mm, GRID_PLOT_MM / grid_w, block_mm / h_mm]
        )
        ax.set_ylim(block_mm, 0)
        ax.set_yticks(ys)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        for y in ys:
            ax.axhline(y, color=s1.GUIDE, lw=0.3, zorder=0)
        lab = ax.get_yaxis_transform()
        if col == 0:
            for y, name in zip(ys, t["alphabet"]):
                ax.text(
                    -1.2 / GRID_PLOT_MM,
                    y,
                    name,
                    transform=lab,
                    ha="right",
                    va="center",
                    fontsize=5,
                )
            for text, y in group_labels:
                ax.text(
                    -1.2 / GRID_PLOT_MM,
                    y,
                    text,
                    transform=lab,
                    ha="right",
                    va="center",
                    fontsize=5,
                    style="italic",
                    color=s1.GROUP_INK,
                )
        obs = 100 * t["observed_agreement"]
        exp = 100 * t["chance_agreement"]
        ax.hlines(ys, exp, obs, color=s1.JOIN, lw=0.8, zorder=1)
        ax.scatter(exp, ys, s=12, marker="|", color=CHANCE_INK, lw=0.7, zorder=2)
        ax.scatter(obs, ys, s=4, color=s1.PURPLE, lw=0, zorder=3, clip_on=False)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="x", labelsize=5)
        ax.set_xlabel("Same class (%)", fontsize=5, labelpad=1.5)
        kax = fig.add_axes(
            [
                (x0 + GRID_KAPPA_X_MM) / grid_w,
                y_bottom / h_mm,
                GRID_KAPPA_MM / grid_w,
                block_mm / h_mm,
            ]
        )
        kax.set_ylim(block_mm, 0)
        kax.set_xlim(0, 1)
        kax.set_yticks([])
        kax.spines["left"].set_visible(False)
        kax.set_xticks([0, 1], labels=["", ""])
        kax.tick_params(axis="x", labelsize=5)
        kappa = t["kappa"].to_list()
        s1.check(min(kappa) >= 0, f"negative mean kappa in {b}")
        kax.barh(ys, kappa, height=0.62 * row_pitch, color=KAPPA_INK, lw=0)
        for y, k in zip(ys, kappa):
            kax.text(
                k + 0.04,
                y,
                f"{k:.2f}",
                ha="left",
                va="center",
                fontsize=5,
                clip_on=False,
            )
        kax.set_xlabel("κ", fontsize=5, labelpad=1.5)
        top = (y_bottom + block_mm + 0.6) / h_mm
        n = int(t.filter(pl.col("alphabet") == "protein20")["n_pairs"][0])
        fig.text(
            x0 / grid_w,
            top,
            f"{bin_title(b)}\nn = {n:,} pairs",
            ha="left",
            va="bottom",
            fontsize=5.5,
            linespacing=1.1,
        )

    handles = [
        (
            Line2D([], [], ls="", marker="|", ms=4.0, color=CHANCE_INK, mew=0.7),
            "expected by chance, from each pair's class make-up",
        ),
        (
            Line2D([], [], ls="", marker="o", ms=2.4, color=s1.PURPLE),
            "observed in the alignment",
        ),
        (Line2D([], [], color=s1.JOIN, lw=0.8), "grey line: joins chance to observed"),
        (
            Patch(color=KAPPA_INK, lw=0),
            "κ, mean over pairs: 0 = agreement expected by chance, "
            "1 = every aligned position in the same class",
        ),
    ]
    fig.legend(
        [h for h, _ in handles],
        [l for _, l in handles],
        loc="upper left",
        bbox_to_anchor=(6.0 / grid_w, 1 - 0.6 / h_mm),
        frameon=False,
        fontsize=6,
        handlelength=1.4,
        borderaxespad=0,
        ncol=2,
        columnspacing=1.5,
    )
    if letter is not None:
        fig.text(
            1.0 / grid_w,
            1 - 0.4 / h_mm,
            letter,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="top",
        )
    fig.text(
        6.0 / grid_w,
        1 - 9.5 / h_mm,
        "Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions, "
        "split by sequence identity of the pair"
        + (
            ""
            if letter
            else ". cys2: only pairs with a cysteine at an aligned position"
        ),
        ha="left",
        va="top",
        fontsize=6,
        color=s1.GROUP_INK,
    )
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.png/.svg ({grid_w} x {h_mm:.0f} mm)")


if __name__ == "__main__":
    # The 7.2 inch figure from the saved tables: nothing is recomputed.
    import sys

    s1.check(
        sys.argv[1:] == ["--no-letter"],
        "run with --no-letter, or use sf1_pfam_class_agreement.py figure",
    )
    tables = s1.REPO / "tables"
    draw_by_identity(
        pl.read_csv(tables / "sf1_pfam_class_agreement_by_identity.csv"),
        pl.read_csv(tables / "sf1_pfam_class_agreement.csv"),
        s1.REPO / "figures/sf1_class_agreement_24_alphabets_by_identity",
        letter=None,
    )
