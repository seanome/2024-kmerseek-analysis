#!/usr/bin/env python3
"""Supplementary Fig. S1, bottom of page 1: panel m (the eight H/P alphabets, residue by
residue) and panel n (k-mer occupancy for hp_lehninger2, PLACEHOLDER numbers).

Panel m reads the classes with scripts/plot_sf1.py's checks (tables/suppfig1_24_values.csv
and kmerseek's alphabets.rs snapshot). Panel n is NOT measured: its curve is the number of
distinct k-mers expected if Swiss-Prot's residues were H/P letters drawn at random, written
on the panel as placeholder data. It is replaced when the k-mer occupancy session's counts
come in.

Writes figures/suppfig1_24_alphabets_mn.{svg,pdf,png}; scripts/assemble_suppfig1.py puts
it under page 1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import plot_sf1 as sf1  # noqa: E402
import pubfig as pf  # noqa: E402

STEM = REPO / "figures/suppfig1_24_alphabets_mn"
W = pf.TWO_COLUMN_MM
H = 62.0
LETTER_PT, TEXT_PT = 8, 6
MONO = "Courier New"

# panel m, mm from the top-left corner
NAME_RIGHT = 36.0
X0 = 37.5
PITCH, SQ, GAP = 2.75, 2.42, 1.3
LEGEND_Y, GROUP_Y, RES_Y, FIRST_ROW_Y, ROW = 5.0, 12.0, 15.6, 19.2, 3.1

# panel n (placeholder): Swiss-Prot 2026_03 residue count, as in panels a-c.
N_RESIDUES = 209_008_777
P_H = 0.5113  # placeholder share of hydrophobic letters
K = np.arange(15, 31)
DARK = "#595959"  # k-mers seen
NEVER = "#D9D9D9"  # possible k-mers never seen


def col_x(j: int) -> float:
    group = (j >= len(sf1.ALWAYS_H)) + (j >= len(sf1.ALWAYS_H) + len(sf1.BORDERLINE))
    return X0 + j * PITCH + group * GAP


def placeholder_seen(k: np.ndarray) -> np.ndarray:
    """Distinct H/P k-mers expected among N random k-mers drawn with P(h) = P_H."""
    seen = []
    for kk in k:
        j = np.arange(kk + 1)
        logc = np.array([np.sum(np.log(np.arange(1, kk + 1))) - np.sum(np.log(np.arange(1, x + 1)))
                         - np.sum(np.log(np.arange(1, kk - x + 1))) for x in j])  # fmt: skip
        p = np.exp(j * np.log(P_H) + (kk - j) * np.log(1 - P_H))  # one k-mer with j h letters
        seen.append(np.sum(np.exp(logc) * -np.expm1(-N_RESIDUES * p)))
    return np.array(seen)


def main() -> int:
    rows = sf1.read_values()
    sf1.add_shares(rows)
    rows = sf1.order_rows(rows)
    hp = sf1.hp_classes(rows)
    names = sorted(hp, key=lambda n: (-sum(v == "h" for v in hp[n].values()), n))
    order = sf1.ALWAYS_H + sf1.BORDERLINE + sf1.ALWAYS_P

    pf.use_style()
    mpl.rcParams["savefig.bbox"] = None
    mpl.rcParams["svg.hashsalt"] = "suppfig1_mn"
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    fig = plt.figure(figsize=(W * pf.MM, H * pf.MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    txt = lambda x, y, s, **kw: ax.text(x, y, s, fontsize=kw.pop("size", TEXT_PT), **kw)

    # ---- panel m ---------------------------------------------------------------------
    txt(1.0, 3.0, "m", size=LETTER_PT, weight="bold", va="center")
    lx = X0
    for cls in ("h", "p", "c"):
        ax.add_patch(Rectangle((lx, LEGEND_Y - SQ / 2), SQ, SQ, facecolor=sf1.FILL[cls], edgecolor="none"))
        txt(lx + SQ / 2, LEGEND_Y, cls, color=sf1.INK[cls], ha="center", va="center_baseline")
        t = txt(lx + SQ + 1.0, LEGEND_Y, sf1.CLASS_NAME[cls], va="center_baseline")
        fig.canvas.draw()
        lx += SQ + 1.0 + t.get_window_extent().width / fig.dpi / pf.MM + 4.0
    j = 0
    for residues, label in sf1.GROUPS:
        x_a, x_b = col_x(j), col_x(j + len(residues) - 1) + SQ
        txt((x_a + x_b) / 2, GROUP_Y - 1.0, label, ha="center", va="baseline")
        ax.plot([x_a, x_b], [GROUP_Y, GROUP_Y], color="black", lw=0.5)
        j += len(residues)
    for j, a in enumerate(order):
        txt(col_x(j) + SQ / 2, RES_Y, a, family=MONO, ha="center", va="center_baseline")
    count_x = col_x(len(order) - 1) + SQ + 5.0
    txt(count_x, RES_Y + 0.8, "residues\nin h\n(of 20)", ha="center", va="baseline", linespacing=0.95)
    for i, n in enumerate(names):
        y = FIRST_ROW_Y + i * ROW
        txt(NAME_RIGHT, y, n, ha="right", va="center_baseline")
        for j, a in enumerate(order):
            cls = hp[n][a]
            ax.add_patch(Rectangle((col_x(j), y - SQ / 2), SQ, SQ, facecolor=sf1.FILL[cls], edgecolor="none"))
            txt(col_x(j) + SQ / 2, y, cls, color=sf1.INK[cls], ha="center", va="center_baseline")
        txt(count_x, y, str(sum(v == "h" for v in hp[n].values())), ha="center", va="center_baseline")

    # ---- panel n: PLACEHOLDER ------------------------------------------------------------
    NX = 118.0
    txt(NX - 6.0, 3.0, "n", size=LETTER_PT, weight="bold", va="center")
    txt(NX, 3.0, "PLACEHOLDER DATA, NOT MEASURED", weight="bold", va="center")
    txt(NX, 6.6, "hp_lehninger2 k-mers in Swiss-Prot, expected if letters were random", va="center")
    seen = placeholder_seen(K)
    possible = 2.0 ** K
    frac = 100 * seen / possible
    axt = fig.add_axes(((NX + 8) / W, 1 - 31.5 / H, (W - NX - 11) / W, 21 / H))
    axt.fill_between(K, frac, 100, color=NEVER, lw=0, label="never seen")
    axt.fill_between(K, 0, frac, color=DARK, lw=0, label="seen at least once")
    axt.set_xlim(K[0], K[-1])
    axt.set_ylim(0, 100)
    axt.set_ylabel("% of the 2$^k$\npossible k-mers")
    axt.set_xticklabels([])
    axt.legend(loc="lower left", fontsize=TEXT_PT, handlelength=1.0, frameon=True,
               facecolor="white", edgecolor="none", framealpha=1)
    axb = fig.add_axes(((NX + 8) / W, 1 - 55.0 / H, (W - NX - 11) / W, 21 / H))
    axb.plot(K, possible, color="black", ls=":", lw=0.8, label="possible, 2$^k$")
    axb.plot(K, seen, color=DARK, lw=1.0, label="seen at least once")
    axb.set_yscale("log")
    axb.set_xlim(K[0], K[-1])
    axb.set_xlabel("k-mer length k (letters)")
    axb.set_ylabel("k-mers")
    axb.legend(loc="upper left", fontsize=TEXT_PT, handlelength=1.6)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(STEM.parent / f"{STEM.name}.{ext}")
    import shrink_png

    png = STEM.with_suffix(".png")
    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)
    print("placeholder % seen at k = 15, 20, 25, 30:", [round(float(f), 1) for f in frac[[0, 5, 10, 15]]])
    print(f"wrote {STEM}.pdf/.svg/.png ({W} x {H} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
