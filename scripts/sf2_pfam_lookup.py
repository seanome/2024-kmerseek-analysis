#!/usr/bin/env python3
"""Pfam lookup, one small plot per identity bin.

This is figures/sf2_pfam_lookup, not the paper's Supplementary Fig. 2 (docs/figure1/SuppFig2).

For every alphabet and every 10-point identity bin of Pfam-A 38.2 seed-alignment pairs:
the share of aligned positions whose two residues fall in the same class (observed, and
expected by chance from each pair's class make-up) and the mean Cohen's kappa.

Every number comes from tables/sf1_pfam_class_agreement_by_identity.csv, written by
scripts/sf1_pfam_class_agreement.py summarise. Bins come from polars
cut(..., left_closed=False) there: each bin leaves out its lower edge and includes its
upper edge. Observed, chance and kappa are means over the pairs where kappa is defined
(chance < 1); only cys2 has pairs where it is not.

    python scripts/sf2_pfam_lookup.py --overwrite   # table, notes and figure
    python scripts/sf2_pfam_lookup.py --recount-cys2 \
        /Users/olga/data/pfam/230_pfam_seed_pair_alignments.parquet

--recount-cys2 scores cys2 again on every pair (about a minute on a laptop) and checks
that numpy.isfinite(kappa) gives the same pair counts per bin as the table.
"""

from __future__ import annotations

import argparse
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # same size on every machine (see plot_suppfig1_24.py)
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1
import pubfig as pf

BY_ID = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
MAIN = REPO / "tables/sf1_pfam_class_agreement.csv"  # for n_letters
OUT_TSV = REPO / "tables/sf2_pfam_lookup.tsv"
OUT_NOTES = REPO / "figures/sf2_pfam_lookup_notes.md"
STEM = REPO / "figures/sf2_pfam_lookup"

DOT_INK = s1.PURPLE  # observed, the figure's existing purple
CHANCE_INK = "#4D4D4D"  # expected by chance: a vertical tick
SMALL_PT = 5.0  # smallest type in the figure

# Layout, mm at printed size
W_MM = pf.TWO_COLUMN_MM  # 183
COLS, ROWS = 5, 2
LABEL_MM = 27.0  # alphabet names, left of the first plot in each row
PANEL_MM = (W_MM - LABEL_MM - 1.0) / COLS  # one small plot plus its kappa column
PLOT_MM = 15.5  # the same-class axis
KAPPA_DX_MM = 17.3  # kappa numbers start this far right of the plot's left edge
ROW_PITCH_MM = 2.2
GROUP_GAP_MM = 2.0
HEAD_MM = 6.0  # bin title and n above each plot
AXIS_MM = 7.5  # x axis below each plot
TOP_MM = 19.0  # header and legend
MAX_H_MM = pf.MAX_HEIGHT_MM  # 170, Nature Biotechnology


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def bin_title(label: str) -> str:
    """'(0.2, 0.3]' -> 'identity >20% to 30%'; '(-inf, 0.1]' -> 'identity ≤10%'."""
    if label == "all":
        return "all identities"
    lo, hi = (s.strip(" ()[]") for s in label.split(","))
    hi_s = "100" if hi == "inf" else f"{round(100 * float(hi))}"
    if lo == "-inf":
        return f"identity ≤{hi_s}%"
    return f"identity >{round(100 * float(lo))}% to {hi_s}%"


def bin_order(label: str) -> float:
    if label == "all":
        return 99.0
    return float(label.split(",")[0].strip("( ").replace("-inf", "-1"))


def order_rows(t: pl.DataFrame) -> pl.DataFrame:
    """Size groups top to bottom; more letters first, ties alphabetical; cys2 first in
    the 2-3 letter group."""
    group = pl.lit(None, dtype=pl.Int64)
    for i, (_, lo, hi) in enumerate(s1.SIZE_GROUPS):
        group = pl.when(pl.col("n_letters").is_between(lo, hi)).then(i).otherwise(group)
    return t.with_columns(
        group.alias("size_group"), (pl.col("alphabet") != "cys2").alias("_not_cys2")
    ).sort(
        ["size_group", "_not_cys2", "n_letters", "alphabet"],
        descending=[False, False, True, False],
    )


def row_positions(
    t: pl.DataFrame,
) -> tuple[list[float], list[tuple[str, float]], float]:
    ys, labels, y, prev = [], [], 0.0, None
    for g in t["size_group"].to_list():
        if g != prev:
            y += GROUP_GAP_MM
            labels.append((s1.SIZE_GROUPS[g][0], y - GROUP_GAP_MM / 2))
            prev = g
        ys.append(y + ROW_PITCH_MM / 2)
        y += ROW_PITCH_MM
    return ys, labels, y


def load() -> pl.DataFrame:
    by_id = pl.read_csv(BY_ID)
    letters = pl.read_csv(MAIN).select("alphabet", "n_letters")
    t = by_id.join(letters, on="alphabet", how="left")
    check(t["n_letters"].null_count() == 0, "alphabet missing from the main table")
    check(t["alphabet"].n_unique() == 24, "expected 24 alphabets")
    check(t["identity_bin"].n_unique() == 11, "expected 10 bins + all")
    check(t.height == 264, f"expected 264 rows, got {t.height}")
    for col in ("kappa", "observed_agreement", "chance_agreement"):
        check(t[col].null_count() == 0 and not t[col].is_nan().any(), f"{col} missing")
    return t


def write_table(t: pl.DataFrame) -> pl.DataFrame:
    out = (
        t.with_columns(
            pl.col("identity_bin")
            .map_elements(bin_title, return_dtype=pl.String)
            .alias("bin"),
            pl.col("identity_bin")
            .map_elements(bin_order, return_dtype=pl.Float64)
            .alias("_o"),
        )
        .sort("_o", "alphabet")
        .select(
            "alphabet",
            "bin",
            pl.col("n_pairs"),
            pl.col("n_kappa_defined").alias("n_pairs_kappa_defined"),
            pl.col("observed_agreement").alias("mean_observed"),
            pl.col("chance_agreement").alias("mean_chance"),
            pl.col("kappa").alias("mean_kappa"),
        )
    )
    out.write_csv(OUT_TSV, separator="\t")
    print(f"wrote {OUT_TSV.relative_to(REPO)}: {out.height} rows")
    return out


def draw(t: pl.DataFrame) -> list[str]:
    bins = sorted(
        [b for b in t["identity_bin"].unique().to_list() if b != "all"], key=bin_order
    )
    check(len(bins) == 10, f"expected 10 bins, got {len(bins)}")
    ref = order_rows(t.filter(pl.col("identity_bin") == bins[0]))
    names = ref["alphabet"].to_list()
    ys, group_labels, block_mm = row_positions(ref)
    cell_h = HEAD_MM + block_mm + AXIS_MM
    h_mm = TOP_MM + ROWS * cell_h + 1.0
    check(h_mm <= MAX_H_MM, f"figure {h_mm:.0f} mm tall, limit {MAX_H_MM:.0f}")

    pf.use_style()
    fig = plt.figure(figsize=(W_MM * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)

    def fx(mm: float) -> float:
        return mm / W_MM

    def fy(mm_from_top: float) -> float:
        return 1 - mm_from_top / h_mm

    # header, then the legend, above the plots
    fig.text(
        fx(1.0),
        fy(1.0),
        "Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions, "
        "split by sequence identity of the pair.",
        ha="left",
        va="top",
        fontsize=6,
    )
    blank = Line2D([], [], ls="", marker="")
    handles = [
        (
            Line2D([], [], ls="", marker="|", ms=4.0, color=CHANCE_INK, mew=0.7),
            "tick: expected by chance, from each pair's class make-up",
        ),
        (
            Line2D([], [], ls="", marker="o", ms=2.4, color=DOT_INK, mew=0),
            "dot: observed in the alignment",
        ),
        (
            blank,
            (
                "kappa: 0 = agreement expected by chance, "
                "1 = every aligned position in the same class"
            ),
        ),
        (
            blank,
            "cys2: tick, dot and kappa use only the pairs with a cysteine at an "
            "aligned position (number in brackets)",
        ),
    ]
    fig.legend(
        [h for h, _ in handles],
        [lab for _, lab in handles],
        loc="upper left",
        bbox_to_anchor=(fx(1.0), fy(4.6)),
        frameon=False,
        fontsize=6,
        handlelength=1.0,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0,
        ncol=1,
    )

    for i, b in enumerate(bins):
        row, col = divmod(i, COLS)
        tb = order_rows(t.filter(pl.col("identity_bin") == b))
        check(tb["alphabet"].to_list() == names, f"row order differs in {b}")
        x0 = LABEL_MM + col * PANEL_MM
        top = TOP_MM + row * cell_h + HEAD_MM  # top of the row block, mm from top
        ax = fig.add_axes([fx(x0), fy(top + block_mm), fx(PLOT_MM), block_mm / h_mm])
        ax.set_ylim(block_mm, 0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for y in ys:
            ax.axhline(y, color=s1.GUIDE, lw=0.3, zorder=0)
        lab = ax.get_yaxis_transform()
        if col == 0:
            for y, name in zip(ys, names):
                ax.text(
                    -1.2 / PLOT_MM, y, name, transform=lab, ha="right",
                    va="center", fontsize=SMALL_PT,
                )  # fmt: skip
            for text, y in group_labels:
                ax.text(
                    -1.2 / PLOT_MM, y, text, transform=lab, ha="right", va="center",
                    fontsize=SMALL_PT, style="italic", color=s1.GROUP_INK,
                )  # fmt: skip
        obs = 100 * tb["observed_agreement"]
        exp = 100 * tb["chance_agreement"]
        ax.scatter(exp, ys, s=12, marker="|", color=CHANCE_INK, lw=0.7, zorder=2)
        ax.scatter(obs, ys, s=4, color=DOT_INK, lw=0, zorder=3, clip_on=False)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="x", labelsize=SMALL_PT, length=2, pad=1)
        ax.set_xlabel("Same class (%)", fontsize=SMALL_PT, labelpad=1.5)

        # kappa numbers, with the heading "kappa" above them
        kx = fx(x0 + KAPPA_DX_MM)
        fig.text(kx, fy(top - 0.3), "kappa", ha="left", va="bottom", fontsize=SMALL_PT)
        for y, name, k, nd in zip(
            ys, names, tb["kappa"].to_list(), tb["n_kappa_defined"].to_list()
        ):
            s = f"{k:.2f}" + (f" ({nd:,})" if name == "cys2" else "")
            fig.text(kx, fy(top + y), s, ha="left", va="center", fontsize=SMALL_PT)

        n = int(tb.filter(pl.col("alphabet") == "protein20")["n_pairs"][0])
        check(
            tb["n_pairs"].n_unique() == 1, f"n_pairs differs between alphabets in {b}"
        )
        fig.text(
            fx(x0),
            fy(top - 2.6),
            f"{bin_title(b)}\nn = {n:,} pairs",
            ha="left",
            va="bottom",
            fontsize=5.5,
            linespacing=1.1,
        )

    s1.assert_no_text_collisions(fig)
    # no type under 5 pt
    sizes = [
        x.get_fontsize() for x in fig.findobj(mpl.text.Text) if x.get_text().strip()
    ]
    check(min(sizes) >= SMALL_PT, f"type under {SMALL_PT} pt: {min(sizes)}")
    n_plots = sum(1 for a in fig.axes if a.get_xlabel() == "Same class (%)")
    check(n_plots == 10, f"{n_plots} small plots, expected 10")
    s1.save(fig, STEM)
    print(f"wrote {STEM.relative_to(REPO)}.pdf/.png/.svg ({W_MM} x {h_mm:.0f} mm)")
    print(f"smallest type {min(sizes)} pt; {n_plots} small plots")
    return names


def write_notes(t: pl.DataFrame) -> None:
    rows = (
        t.filter(pl.col("alphabet") == "cys2")
        .with_columns(
            pl.col("identity_bin")
            .map_elements(bin_order, return_dtype=pl.Float64)
            .alias("_o")
        )
        .sort("_o")
    )
    lines = [
        "# SF2 Pfam lookup: facts for the caption",
        "",
        "Source: `tables/sf1_pfam_class_agreement_by_identity.csv`, written by",
        "`scripts/sf1_pfam_class_agreement.py summarise` from the per-pair scores of",
        "Sherlock job 56446214. The pairs are up to 6 random pairs per family from the",
        "Pfam-A 38.2 seed alignments (`Pfam-A.seed.gz`, random seed 0), kept when they",
        "have at least 50 aligned positions where both residues are standard.",
        "",
        "Bin rule: each 10-point identity bin leaves out its lower edge and includes its",
        "upper edge (polars `cut(..., left_closed=False)`). The first bin includes",
        "identity 0. Identity is the pair's sequence identity over the alignment",
        "(`seqid_ali`).",
        "",
        "Means of observed share, chance share and kappa are over the pairs where kappa",
        "is defined (chance share below 1). Only cys2 has pairs where it is not: pairs",
        "where neither sequence has a cysteine at any aligned position.",
        "",
        "| bin | pairs | cys2 pairs with kappa defined |",
        "|---|---:|---:|",
    ]
    for r in rows.iter_rows(named=True):
        lines.append(
            f"| {bin_title(r['identity_bin'])} | {r['n_pairs']:,} "
            f"| {r['n_kappa_defined']:,} |"
        )
    lines.append("")
    lines.append(
        "The all-identities row is in `tables/sf2_pfam_lookup.tsv` only; it is not drawn."
    )
    OUT_NOTES.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_NOTES.relative_to(REPO)}")


def recount_cys2(pairs_path: Path, t: pl.DataFrame) -> None:
    """Score cys2 on every pair again and count finite kappa per bin with numpy."""
    import hp_conservation_utils as hc
    import sf1_pfam_class_agreement as sf1

    sf1.register_alphabets()
    pairs = pl.read_parquet(pairs_path)
    ids = pairs["seqid_ali"].to_numpy()
    n_cols, kap = [], []
    for q, tt in pairs.select("qaln", "taln").iter_rows():
        r = hc.pair_stats(q, tt, alphabets=["cys2"], n_shuffle=0)
        n_cols.append(r[0]["n_cols"] if r else 0)
        kap.append(r[0]["kappa"] if r else np.nan)
    n_cols, kap = np.array(n_cols), np.array(kap)
    keep = n_cols >= sf1.MIN_COLS
    edges = [i / 10 for i in range(11)]
    want = t.filter(pl.col("alphabet") == "cys2")
    for lo, hi in pairwise(edges):
        in_bin = keep & (ids <= hi) & ((ids > lo) if lo > 0 else True)
        if hi == 1.0:
            in_bin = keep & (ids > lo)
        label = f"({'-inf' if lo == 0 else lo}, {'inf' if hi == 1.0 else hi}]"
        row = want.filter(pl.col("identity_bin") == label)
        n_all, n_fin = int(in_bin.sum()), int(np.isfinite(kap[in_bin]).sum())
        ok = n_all == row["n_pairs"][0] and n_fin == row["n_kappa_defined"][0]
        print(
            f"{bin_title(label):22s} pairs {n_all:6,}  finite {n_fin:6,}  {'ok' if ok else 'DIFFERS'}"
        )
        check(ok, f"cys2 recount differs in {label}")


ARGS = argparse.Namespace(overwrite=False)


def main() -> None:
    global ARGS
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--overwrite", action="store_true", help="redraw an existing SF2")
    p.add_argument("--recount-cys2", type=Path, help="alignments parquet to rescore")
    ARGS = p.parse_args()
    t = load()
    if ARGS.recount_cys2:
        recount_cys2(ARGS.recount_cys2, t)
        return
    for stem_ext in ("pdf", "svg", "png"):
        check(
            not (STEM.parent / f"{STEM.name}.{stem_ext}").exists() or ARGS.overwrite,
            f"{STEM.name}.{stem_ext} exists; pass --overwrite to redraw",
        )
    s1.check_matplotlib()  # before the table is written
    s1.check_fonts()
    write_table(t)
    names = draw(t)
    print("row order:", ", ".join(names))
    check(all(n.startswith("hp_") for n in names[-8:]), "last eight are not all hp_*")
    write_notes(t)


if __name__ == "__main__":
    main()
