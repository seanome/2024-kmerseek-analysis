#!/usr/bin/env python3
"""Panel f of Supplementary Fig. 1: each alphabet's gain in κ over the 20 amino acids.

κ (Cohen's kappa) is the agreement in class between aligned residues beyond chance. Δκ is an
alphabet's mean κ over the Pfam seed pairs of one identity bin, minus protein20's in the same
bin. This is Olga's drawing of 2026-12-22, panel b of Figure 1 v15. She moved it here on
2026-12-24, when Figure 1b became two bars. The colours are those of Figure 1 v16.

Inputs, in tables/:
  sf1_pfam_class_agreement_by_identity.csv   mean κ of 24 alphabets in ten identity bins
  sf1_ced9_bcl2_pfam_pair.csv                κ of one pair, the Bcl-2 domains of CED-9 and BCL2

    python scripts/plot_suppfig1_kappa_gain.py   writes figures/suppfig1_kappa_gain.{svg,pdf,png}
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # same size on every machine (see plot_suppfig1_24.py)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

check = s1.check
BY_IDENTITY = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
PAIR = REPO / "tables/sf1_ced9_bcl2_pfam_pair.csv"
STEM = REPO / "figures/suppfig1_kappa_gain"
W_MM, H_MM = 7.2 * 25.4 / 2, 81.2  # half the page, as tall as panels b and g together

REF, HP = "protein20", "hp_lehninger2"
MAIN = {REF: "#152d40", "dayhoff6": "#8B7A9F", HP: "#C4A5B5"}  # Figure 1 v16's colours
OTHER = "#999999"
HP_BAND = "#E7DBE1"  # the range of the HP alphabets, as in Supplementary Fig. 2b
BAR = "#9aa5ad"
GRID = "#d1dce2"
EXAMPLE = "(0.2, 0.3]"  # the bracket, on the identity bin of Fig. 1b
Y_MIN, Y_MAX = -0.02, 0.4


def read_gains():
    """The ten bins' mean identity (%) and pairs, each alphabet's Δκ per bin, and κ itself."""
    with BY_IDENTITY.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["identity_bin"] != "all"]
    by = {(r["alphabet"], r["identity_bin"]): r for r in rows}
    alphabets = sorted({a for a, _ in by})
    bins = sorted({b for _, b in by}, key=lambda b: float(by[REF, b]["mean_identity"]))
    check(len(by) == len(rows) == 240, f"{len(rows)} rows, not 24 alphabets x 10 bins")
    check(len(bins) == 10 and len(alphabets) == 24, "not 24 alphabets and 10 bins")
    pairs = [int(by[REF, b]["n_pairs"]) for b in bins]
    check(sum(pairs) == 148_482, f"{sum(pairs):,} pairs, the legend says 148,482")
    check(
        all(int(by[a, b]["n_pairs"]) == n for a in alphabets for b, n in zip(bins, pairs)),
        "the alphabets have different numbers of pairs in a bin",
    )  # fmt: skip
    kappa = {key: float(r["kappa"]) for key, r in by.items()}
    gain = {a: [kappa[a, b] - kappa[REF, b] for b in bins] for a in alphabets}
    identity = [100 * float(by[REF, b]["mean_identity"]) for b in bins]
    return bins, identity, pairs, gain, kappa


def read_pair():
    """Identity (%) of the CED-9 and BCL2 domains, and each alphabet's Δκ for this pair."""
    with PAIR.open(encoding="utf-8", newline="") as f:
        by = {r["alphabet"]: r for r in csv.DictReader(f)}
    check(len(by) == 24, "the CED-9 and BCL2 table does not have 24 alphabets")
    check({r["n_cols"] for r in by.values()} == {"99"}, "not 99 aligned positions")
    base = float(by[REF]["kappa"])
    gain = {a: float(r["kappa"]) - base for a, r in by.items()}
    return 100 * float(by[REF]["seqid_ali"]), gain


def star(colour: str, size: float) -> Line2D:
    return Line2D([], [], ls="", marker="*", ms=size, mfc=colour, mec="white", mew=0.3)


def main() -> None:
    bins, identity, pairs, gain, kappa = read_gains()
    pair_identity, pair_gain = read_pair()
    hp = [a for a in gain if a.startswith("hp_")]
    others = [a for a in gain if a not in hp and a not in MAIN]
    check(len(hp) == 8 and len(others) == 14, f"{len(hp)} HP, {len(others)} others")
    drawn = [v for a in gain for v in gain[a]] + [pair_gain[a] for a in MAIN]
    check(Y_MIN < min(drawn) and max(drawn) < Y_MAX, "a value leaves the axis")
    check(  # the title: every HP alphabet, in every bin
        all(v > 0 for a in hp for v in gain[a]), "an HP alphabet is not above protein20"
    )

    pf.use_style()
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

    def text_mm(x, y, s, **kw):
        fig.text(x / W_MM, 1 - y / H_MM, s, va="top", **kw)

    def axes_mm(x, y, w, h, **kw):  # y from the top
        return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM], **kw)

    text_mm(1.0, 0.8, "f", fontsize=8, fontweight="bold")
    text_mm(
        6, 1.1, "HP classes agree beyond chance more than amino acids do", fontsize=7
    )
    grey = {"fontsize": 5.5, "color": s1.GROUP_INK}
    text_mm(6, 4.7, f"{sum(pairs):,} pairs of Pfam-A 38.2 seed sequences, in 10-point identity bins", **grey)  # fmt: skip

    line = {"lw": 1.0, "marker": "o", "ms": 3}
    key = [
        (Line2D([], [], color=MAIN[REF], **line), "protein20 (amino acids), at 0"),
        (Line2D([], [], color=MAIN["dayhoff6"], **line), "dayhoff6 (6 substitution groups)"),
        (Line2D([], [], color=MAIN[HP], **line), f"HP in Fig. 1 ({HP})"),
        (Patch(color=HP_BAND, lw=0), "range of the 8 HP alphabets"),
        (Line2D([], [], color=OTHER, lw=0.6), f"{len(others)} other alphabets"),
        (tuple(star(c, 5) for c in MAIN.values()), "CED-9 vs BCL2, this pair’s own Δκ"),
    ]  # fmt: skip
    fig.legend(
        [h for h, _ in key], [t for _, t in key], loc="upper left", ncol=2,
        bbox_to_anchor=(6 / W_MM, 1 - 7.8 / H_MM), fontsize=6, handlelength=2.4,
        columnspacing=2.0, borderaxespad=0, borderpad=0,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
    )  # fmt: skip
    text_mm(6, 16.6, "κ (Cohen’s kappa): 0 = agreement expected by chance, 1 = all in the same class.", **grey)  # fmt: skip
    text_mm(
        6, 19.0, "Δκ: an alphabet’s mean κ minus protein20’s in the same bin.", **grey
    )

    x_mm, w_mm = 13.0, 75.0
    ax = axes_mm(x_mm, 22.6, w_mm, 37.4)
    low, high = ([f(gain[a][i] for a in hp) for i in range(10)] for f in (min, max))
    ax.fill_between(identity, low, high, color=HP_BAND, lw=0, zorder=0.4)
    ticks = [0, 0.1, 0.2, 0.3, 0.4]
    for v in ticks:
        ax.axhline(v, color=GRID, lw=0.4, zorder=0.5)
    for a in others:
        ax.plot(identity, gain[a], color=OTHER, lw=0.6, zorder=1)
    for z, a in enumerate(
        ["dayhoff6", HP, REF]
    ):  # protein20 last, over the lines beside it
        ax.plot(identity, gain[a], color=MAIN[a], zorder=2 + z, **line)
        ax.plot(pair_identity, pair_gain[a], ls="", marker="*", ms=6.5, mfc=MAIN[a],
                mec="white", mew=0.4, zorder=8 + z)  # fmt: skip
    ax.annotate("CED-9 vs BCL2", (pair_identity, pair_gain[HP]), xytext=(5, 0),
                textcoords="offset points", va="center_baseline", fontsize=6)  # fmt: skip
    ax.annotate("gbmr4", (identity[5], gain["gbmr4"][5]), xytext=(9, 13),
                textcoords="offset points", fontsize=6, color=s1.GROUP_INK,
                arrowprops={"arrowstyle": "-", "lw": 0.5, "color": s1.GROUP_INK,
                            "shrinkA": 0, "shrinkB": 0})  # fmt: skip
    # the bracket: HP's gain in the bin of Fig. 1b
    i = bins.index(EXAMPLE)
    x, top = identity[i] + 2.6, gain[HP][i]
    ax.plot([x, x], [0, top], color="black", lw=0.7, zorder=6)
    for v in (0, top):
        ax.plot([x - 1.2, x + 1.2], [v, v], color="black", lw=0.7, zorder=6)
    ax.annotate(f"{top:.2f}", (x, 0.166), xytext=(2, 0), textcoords="offset points",
                va="center_baseline", fontsize=6, fontweight="bold", zorder=7)  # fmt: skip
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_yticks(ticks)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)

    bars = axes_mm(x_mm, 62.2, w_mm, 8.2)
    bars.bar(identity, pairs, width=4.8, color=BAR, lw=0)
    for x, n in zip(identity, pairs):
        bars.annotate(f"{n:,}", (x, n), xytext=(0, 1.2), textcoords="offset points",
                      ha="center", va="bottom", fontsize=5)  # fmt: skip
    bars.set_ylim(0, 40_000)
    bars.set_yticks([0, 20_000, 40_000], ["0", "20k", "40k"])
    bars.set_xticks(range(0, 101, 20))
    bars.set_xlabel("Sequence identity of the pair (%)")
    for axes, label in ((ax, "Δκ, gain over protein20"), (bars, "Pairs")):
        axes.set_xlim(0, 100)
        axes.set_ylabel(label)
        axes.yaxis.set_label_coords(-8.6 / w_mm, 0.5)

    text_mm(6, 78.3, f"Bracket: HP at >20% to 30% identity, Δκ = {kappa[HP, EXAMPLE]:.3f} − "
            f"{kappa[REF, EXAMPLE]:.3f} (protein20) = {top:.2f}", fontsize=6)  # fmt: skip
    s1.assert_no_text_collisions(fig)
    s1.save(fig, STEM)
    print(f"wrote {STEM}.pdf/.svg/.png ({W_MM:.2f} x {H_MM} mm)")
    print("CED-9 vs BCL2:", {a: round(pair_gain[a], 3) for a in MAIN})


if __name__ == "__main__":
    main()
