"""SF1 panel: share of aligned Pfam seed positions in the same class, observed and by chance.

Drawn from tables/sf1_pfam_class_agreement.csv by scripts/sf1_pfam_class_agreement.py
figure. Row order, size groups, colours and the text-overlap check are those of
scripts/plot_suppfig1_24.py, so the rows line up with the five-panel figure.
"""

from __future__ import annotations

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
KAPPA_INK = s1.PURPLE  # kappa bars: measured on aligned pairs, as in SFig1 d
CHANCE_INK = "#4D4D4D"  # chance: a vertical tick, a mark SFig1 and Figure 1 do not use


def check_inputs(main: pl.DataFrame, by_id: pl.DataFrame, pair: pl.DataFrame) -> None:
    """Stop before any figure is written if a table is not the full, expected shape."""
    s1.check(main.height == 24 and main["alphabet"].n_unique() == 24, "main: 24 rows")
    s1.check(
        by_id.height == 11 * 24 and by_id["identity_bin"].n_unique() == 11,
        f"by-identity table: expected 10 bins + all for 24 alphabets, got {by_id.height}",
    )
    s1.check(by_id["mean_identity"].null_count() == 0, "mean_identity missing")
    s1.check(pair.height == 24, "CED-9 vs BCL2 table needs 24 rows")
    for t, name in [(main, "main"), (by_id, "by-identity")]:
        k = t["kappa"]
        s1.check(k.null_count() == 0 and not k.is_nan().any(), f"{name}: kappa missing")


def check_captions(main: pl.DataFrame, by_id: pl.DataFrame, pair: pl.DataFrame) -> None:
    """Stop if a number the two captions quote is not what the tables give.

    The captions are written by hand; this recomputes each number they quote and
    checks the caption holds it, so a rerun on new data cannot leave them stale.
    """
    sup = (s1.REPO / "figures/suppfig1_24_alphabets_caption.md").read_text()
    vs = (
        s1.REPO / "figures/sf1_pfam_class_agreement_vs_identity_caption.md"
    ).read_text()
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
    # every H/P interval above protein20's in every bin, both resampling methods
    for b in by_id["identity_bin"].unique():
        g = by_id.filter(pl.col("identity_bin") == b)
        p = g.filter(pl.col("alphabet") == "protein20").row(0, named=True)
        h = g.filter(pl.col("alphabet").is_in(hp))
        s1.check(
            h["kappa_lo"].min() > p["kappa_hi"]
            and h["kappa_family_lo"].min() > p["kappa_family_hi"],
            f"an H/P interval overlaps protein20's in bin {b}: caption claim fails",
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
    cp = pair.filter(pl.col("alphabet") == "protein20").row(0, named=True)
    kstar_cys2 = int(values.filter(pl.col("alphabet") == "cys2")["kstar"][0])
    want = {
        "suppfig1_24_alphabets_caption.md": (
            sup,
            [
                f"{counts:,}",
                f"({kstar_cys2})",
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
                f"({c_claim['kappa_nonzero']:.2f} at 20–30%",
                f"{c_claim['kappa']:.2f} for all {c_claim['n_kappa_defined']:,}",
                f"at most {w_fam:.3f} wide, against {w_pair:.3f}",
            ],
        ),
        "sf1_pfam_class_agreement_vs_identity_caption.md": (
            vs,
            [
                f"the {p20_all['n_pairs']:,} Pfam",
                f"({cp['n_cols']} aligned positions, {100 * cp['seqid_ali']:.1f}% identity)",
                f"at most {w_pair:.3f} wide",
                f"at most {w_fam:.3f} wide",
                f"{c_all['n_kappa_defined']:,} pairs",
                f"in {c_all['n_kappa_zero']:,} of them",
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
    """'(0.2, 0.3]' -> 'identity >20–30%'; 'all' -> 'all identities'."""
    if label == "all":
        return "all identities"
    lo, hi = (s.strip(" ()[]") for s in label.split(","))
    lo_s = "0" if lo == "-inf" else f"{round(100 * float(lo))}"
    hi_s = "100" if hi == "inf" else f"{round(100 * float(hi))}"
    return f"identity >{lo_s}–{hi_s}%" if lo != "-inf" else f"identity ≤{hi_s}%"


def draw_by_identity(
    by_id: pl.DataFrame, main: pl.DataFrame, stem: Path, letter: str = "f"
) -> None:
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
    ys0, groups0, block0 = s1.row_positions(ref)
    ys = [y * GRID_SCALE for y in ys0]
    group_labels = [(g, y * GRID_SCALE) for g, y in groups0]
    block_mm = block0 * GRID_SCALE
    row_pitch = s1.ROW_MM * GRID_SCALE
    cell_h = GRID_HEAD_MM + block_mm + GRID_AXIS_MM
    legend_mm = 11.0
    h_mm = legend_mm + 2 * cell_h
    s1.check(h_mm <= 170, f"figure {h_mm:.0f} mm tall, limit 170")
    fig = plt.figure(figsize=(GRID_W_MM * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)

    for i, b in enumerate(bins):
        row, col = divmod(i, GRID_COLS)
        t = s1.order_rows(t_all.filter(pl.col("identity_bin") == b))
        s1.check(t["alphabet"].to_list() == ref["alphabet"].to_list(), f"row order {b}")
        x0 = GRID_LABEL_MM + col * GRID_PANEL_MM
        y_bottom = h_mm - legend_mm - (row + 1) * cell_h + GRID_AXIS_MM
        ax = fig.add_axes(
            [x0 / GRID_W_MM, y_bottom / h_mm, GRID_PLOT_MM / GRID_W_MM, block_mm / h_mm]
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
        ax.scatter(obs, ys, s=4, color=s1.PURPLE, lw=0, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="x", labelsize=5)
        ax.set_xlabel("Same class (%)", fontsize=5, labelpad=1.5)
        kax = fig.add_axes(
            [
                (x0 + GRID_KAPPA_X_MM) / GRID_W_MM,
                y_bottom / h_mm,
                GRID_KAPPA_MM / GRID_W_MM,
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
            x0 / GRID_W_MM,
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
        bbox_to_anchor=(6.0 / GRID_W_MM, 1 - 0.6 / h_mm),
        frameon=False,
        fontsize=6,
        handlelength=1.4,
        borderaxespad=0,
        ncol=2,
        columnspacing=1.5,
    )
    fig.text(
        1.0 / GRID_W_MM,
        1 - 0.4 / h_mm,
        letter,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        6.0 / GRID_W_MM,
        1 - 9.5 / h_mm,
        "Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions, "
        "split by sequence identity of the pair",
        ha="left",
        va="top",
        fontsize=6,
        color=s1.GROUP_INK,
    )
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.png/.svg ({GRID_W_MM} x {h_mm:.0f} mm)")


# ---------------------------------------------------------------------------
# Identity on the x axis: kappa and same-class share against pair identity
# ---------------------------------------------------------------------------
# Figure 1 v14 colours (PR 255), so an alphabet has one colour across figures.
FIG1_INK = {
    "protein20": "#152d40",
    "dayhoff6": "#009E73",
    # cys2: Okabe-Ito blue, not Figure 1 v14's vermillion #D55E00, which is hard to
    # tell from the H/P pink in thin lines and small stars (Olga, 2026-12-19)
    "cys2": "#0072B2",
}
HP_PINK = "#CC79A7"  # the eight H/P alphabets
HP_TINT = "#E8BCD6"
OTHER_GREY = "#C8C8C8"
B_ALPHABETS = ["protein20", "dayhoff6", "hp_lehninger2", "cys2"]  # panel b


def _colour(name: str) -> str:
    if name.startswith("hp_"):
        return HP_PINK
    return FIG1_INK.get(name, OTHER_GREY)


def _mark_pair(
    ax,
    pair: pl.DataFrame,
    col: str,
    scale: float,
    names: list[str],
    text_y: float,
    tip_y: float,
) -> None:
    """CED-9 vs BCL2: a star per alphabet at its identity, and an arrow naming it."""
    x = 100 * float(pair["seqid_ali"][0])
    for n in names:
        v = scale * float(pair.filter(pl.col("alphabet") == n)[col][0])
        ax.plot(
            x,
            v,
            ls="",
            marker="*",
            ms=8,
            mfc=_colour(n),
            mec="white",
            mew=0.4,
            zorder=6,
        )
    ax.annotate(
        "CED-9 vs BCL2",
        xy=(x, tip_y),
        xytext=(x, text_y),
        ha="center",
        va="bottom",
        fontsize=6,
        arrowprops=dict(
            arrowstyle="-|>",
            lw=0.6,
            color="black",
            mutation_scale=5,
            shrinkA=0.5,
            shrinkB=0.5,
        ),
    )


def draw_vs_identity(by_id: pl.DataFrame, stem: Path, pair: pl.DataFrame) -> None:
    # The legend always lists the CED-9 vs BCL2 stars, so the pair is required.
    s1.check(
        pair is not None and pair.height == 24, "CED-9 vs BCL2 table needs 24 rows"
    )
    t = by_id.filter(pl.col("identity_bin") != "all").sort("mean_identity")
    s1.check(t["mean_identity"].null_count() == 0, "mean_identity missing")
    names = t["alphabet"].unique().sort().to_list()
    s1.check(len(names) == 24, f"expected 24 alphabets, got {len(names)}")
    s1.check(t.height == 240, f"expected 24 x 10 rows, got {t.height}")
    hp = [n for n in names if n.startswith("hp_")]
    s1.check(len(hp) == 8, f"expected 8 H/P alphabets, got {hp}")

    pf.use_style()
    w_mm, h_mm = pf.TWO_COLUMN_MM, 104.0
    bottom_mm, nh_mm, gap_mm, ph_mm = 10.0, 15.0, 3.0, 55.0  # x axis, n bars, gap, main
    main_y = bottom_mm + nh_mm + gap_mm
    fig = plt.figure(figsize=(w_mm * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)
    pos = {"a": (14.0, 72.0), "b": (106.0, 72.0)}
    axs = {
        k: fig.add_axes([x / w_mm, main_y / h_mm, w / w_mm, ph_mm / h_mm])
        for k, (x, w) in pos.items()
    }
    n_axs = {
        k: fig.add_axes([x / w_mm, bottom_mm / h_mm, w / w_mm, nh_mm / h_mm])
        for k, (x, w) in pos.items()
    }

    # a: kappa against identity, every alphabet; context first, highlight last
    ax = axs["a"]
    order = [n for n in names if _colour(n) == OTHER_GREY] + hp + list(FIG1_INK)
    for n in order:
        g = t.filter(pl.col("alphabet") == n)
        x = 100 * g["mean_identity"]
        if n in hp:
            ax.plot(
                x,
                g["kappa"],
                color=HP_TINT if n != "hp_lehninger2" else HP_PINK,
                lw=0.7 if n != "hp_lehninger2" else 1.2,
                zorder=2 + (n == "hp_lehninger2"),
            )
        elif n in FIG1_INK:
            c = FIG1_INK[n]
            ax.plot(x, g["kappa"], color=c, lw=1.2, marker="o", ms=2.4, zorder=4)
        else:
            ax.plot(x, g["kappa"], color=OTHER_GREY, lw=0.6, zorder=1)
    g = t.filter(pl.col("alphabet") == "hp_lehninger2")
    ax.plot(
        100 * g["mean_identity"],
        g["kappa"],
        ls="",
        marker="o",
        ms=2.4,
        color=HP_PINK,
        zorder=4,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    star_names = ["protein20", "dayhoff6", "hp_lehninger2", "cys2"]
    top = max(
        float(pair.filter(pl.col("alphabet") == n)["kappa"][0]) for n in star_names
    )
    _mark_pair(ax, pair, "kappa", 1.0, star_names, top + 0.2, top + 0.03)
    ax.set_ylabel("κ, mean over pairs")

    # b: same-class share, observed and by chance, the four highlighted alphabets
    ax = axs["b"]
    for n in B_ALPHABETS:
        g = t.filter(pl.col("alphabet") == n)
        x = 100 * g["mean_identity"]
        c = _colour(n)
        ax.plot(
            x,
            100 * g["chance_agreement"],
            color=c,
            lw=0.8,
            ls=(0, (2, 1.5)),
            zorder=2,
        )
        ax.plot(
            x,
            100 * g["observed_agreement"],
            color=c,
            lw=1.2,
            marker="o",
            ms=2.4,
            zorder=3,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    # the arrow points at the H/P star; cys2's star sits near 98%, above it
    hp = 100 * float(
        pair.filter(pl.col("alphabet") == "hp_lehninger2")["observed_agreement"][0]
    )
    _mark_pair(ax, pair, "observed_agreement", 100.0, B_ALPHABETS, hp + 10, hp + 3)
    ax.set_ylabel("Aligned positions, same class (%)")

    # n pairs in each bin, under both panels on the same identity axis
    nb = t.filter(pl.col("alphabet") == "protein20")
    s1.check(nb.height == 10, "expected 10 identity bins")
    for k, nax in n_axs.items():
        x = (100 * nb["mean_identity"]).to_list()
        n = nb["n_pairs"].to_list()
        nax.bar(x, n, width=6.0, color="#999999", lw=0)
        for xi, ni in zip(x, n):
            nax.text(
                xi,
                ni + 600,
                f"{ni:,}",
                ha="center",
                va="bottom",
                fontsize=5,
                clip_on=False,
            )
        nax.set_xlim(0, 100)
        nax.set_ylim(0, 1.25 * max(n))
        top = 1.25 * max(n)
        step = 20000 if top > 40000 else 10000 if top > 20000 else 5000
        ticks = list(range(0, int(top) + 1, step))
        nax.set_yticks(ticks, labels=[f"{v // 1000}k" if v else "0" for v in ticks])
        nax.set_ylabel("Pairs (n)")
        nax.set_xlabel("Sequence identity of the pair (%)")
        axs[k].set_xticks(nax.get_xticks(), labels=[])

    for k, ax in axs.items():
        ax.text(
            -12.0 / pos[k][1],
            1.02,
            k,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    # legends, above the panels
    la = [
        (
            Line2D([], [], color=FIG1_INK["protein20"], lw=1.2, marker="o", ms=2.4),
            "protein20 (amino acids)",
        ),
        (
            Line2D([], [], color=HP_PINK, lw=1.2, marker="o", ms=2.4),
            "hp_lehninger2 (hydrophobic or polar)",
        ),
        (
            Line2D([], [], color=HP_TINT, lw=0.7),
            "the other 7 hydrophobic/polar (H/P) alphabets, 2 with C apart",
        ),
        (
            Line2D([], [], color=FIG1_INK["dayhoff6"], lw=1.2, marker="o", ms=2.4),
            "dayhoff6 (Dayhoff's 6 substitution groups)",
        ),
        (
            Line2D([], [], color=FIG1_INK["cys2"], lw=1.2, marker="o", ms=2.4),
            "cys2 (cysteine or not)",
        ),
        (Line2D([], [], color=OTHER_GREY, lw=0.6), "the other 13 alphabets"),
        (
            Line2D(
                [], [], ls="", marker="*", ms=7, mfc="#777777", mec="white", mew=0.4
            ),
            "CED-9 vs BCL2, one pair (Pfam Bcl-2 domain)",
        ),
    ]
    fig.legend(
        [h for h, _ in la],
        [l for _, l in la],
        loc="upper left",
        bbox_to_anchor=(1.0 / w_mm, 1 - 0.8 / h_mm),
        frameon=False,
        ncol=2,
        fontsize=6,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0,
    )
    lb = [
        (
            Line2D([], [], color="#555555", lw=1.2, marker="o", ms=2.4),
            "observed in the alignment",
        ),
        (
            Line2D(
                [],
                [],
                color="#555555",
                lw=0.8,
                ls=(0, (2, 1.5)),
            ),
            "expected by chance, from each pair's class make-up",
        ),
    ]
    fig.legend(
        [h for h, _ in lb],
        [l for _, l in lb],
        loc="upper left",
        bbox_to_anchor=(pos["b"][0] / w_mm, 1 - 0.8 / h_mm),
        frameon=False,
        ncol=1,
        fontsize=6,
        handlelength=2.4,
        borderaxespad=0,
    )
    fig.text(
        1.0 / w_mm,
        1 - 13.2 / h_mm,
        "κ: 0 = agreement expected by chance, 1 = every aligned position "
        "in the same class.  Pfam-A 38.2 seed pairs, ≥50 aligned positions, "
        "10-point identity bins drawn at their mean identity",
        fontsize=5.5,
        color=s1.GROUP_INK,
        va="top",
    )
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.png/.svg ({w_mm} x {h_mm:.0f} mm)")
