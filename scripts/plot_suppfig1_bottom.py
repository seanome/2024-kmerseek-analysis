#!/usr/bin/env python3
"""Older figures/SuppFig1.pdf, panel m: the eight HP alphabets residue by residue.

Reads the classes with scripts/plot_sf1.py's checks (tables/suppfig1_24_values.csv and
kmerseek's alphabets.rs snapshot). Panel n, a placeholder for k-mer occupancy, was removed at
Olga's request (2026-12-21): panel c shows the measured occupancy.

Writes figures/suppfig1_24_alphabets_m.{svg,pdf,png}; scripts/assemble_suppfig1.py puts
it under page 1. With --sf1: panel b of the new Supplementary Fig. 1,
figures/suppfig1_hp_residues_half.{svg,pdf,png}, which
scripts/assemble_suppfig1_suppfig2.py places.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import plot_sf1 as sf1  # noqa: E402
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

STEM = REPO / "figures/suppfig1_24_alphabets_m"
W = pf.TWO_COLUMN_MM
H = 44.0
LETTER_PT, TEXT_PT = 8, 6
MONO = "Courier New"

# panel m, mm from the top-left corner
NAME_RIGHT = 36.0
X0 = 37.5
PITCH, SQ, GAP = 2.75, 2.42, 1.3
LEGEND_Y, GROUP_Y, RES_Y, FIRST_ROW_Y, ROW = 5.0, 12.0, 15.6, 19.2, 3.1
LETTER_Y = 3.0


# Panel b of the new Supplementary Fig. 1 (2026-12-22): the same grid in half a 7.2 inch page.
# 44 mm tall until 2026-12-24, when the E-value panel moved under it to make room for panel f.
HALF = {"STEM": REPO / "figures/suppfig1_hp_residues_half", "W": 7.2 * 25.4 / 2, "LETTER": "b",
        "NAME_RIGHT": 29.5, "X0": 31.0, "PITCH": 2.4, "SQ": 2.1, "H": 36.5,
        "LETTER_Y": 2.2, "LEGEND_Y": 2.2, "GROUP_Y": 7.7, "RES_Y": 10.6, "FIRST_ROW_Y": 13.7,
        "ROW": 3.0}  # fmt: skip
# Its colours (Olga, 2026-12-23): Seanome's Antique Gold for hydrophobic, Mid Teal for polar.
# Letters need a contrast of 4.5:1: white on Mid Teal has 4.9, black on the grey 7.4. Panel m of the older figure keeps
# plot_sf1.py's amber and light blue.
HALF_FILL = {"h": "#BFA065", "p": "#2D7A8F"}
HALF_INK = {"h": "black", "p": "white", "c": "black"}


def col_x(j: int) -> float:
    group = (j >= len(sf1.ALWAYS_H)) + (j >= len(sf1.ALWAYS_H) + len(sf1.BORDERLINE))
    return X0 + j * PITCH + group * GAP


def main() -> int:
    """Draw, then put back the sizes and colours that --sf1 changes, for a next call."""
    sizes = {k: globals()[k] for k in HALF if k != "LETTER"}
    fill, ink = dict(sf1.FILL), dict(sf1.INK)
    try:
        return draw()
    finally:
        globals().update(sizes)
        sf1.FILL.update(fill)
        sf1.INK.update(ink)


def draw() -> int:
    letter = "m"
    if sys.argv[1:] not in ([], ["--sf1"]):
        raise SystemExit(f"STOP: unknown arguments {sys.argv[1:]}; use --sf1 or none")
    if sys.argv[1:]:
        letter = HALF["LETTER"]
        globals().update({k: v for k, v in HALF.items() if k != "LETTER"})
        sf1.FILL.update(HALF_FILL)
        sf1.INK.update(HALF_INK)
    rows = sf1.read_values()
    sf1.add_shares(rows)
    rows = sf1.order_rows(rows)
    hp = sf1.hp_classes(rows)
    names = sorted(hp, key=lambda n: (-sum(v == "h" for v in hp[n].values()), n))
    order = sf1.ALWAYS_H + sf1.BORDERLINE + sf1.ALWAYS_P

    pf.use_style()
    mpl.rcParams["savefig.bbox"] = None
    mpl.rcParams["svg.hashsalt"] = "suppfig1_m"
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    fig = plt.figure(figsize=(W * pf.MM, H * pf.MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    txt = lambda x, y, s, **kw: ax.text(x, y, s, fontsize=kw.pop("size", TEXT_PT), **kw)

    # ---- panel m ---------------------------------------------------------------------
    txt(1.0, LETTER_Y, letter, size=LETTER_PT, weight="bold", va="center")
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
    count_x = col_x(len(order) - 1) + SQ + 4.6
    txt(count_x, RES_Y + 0.8, "residues\nin h\n(of 20)", ha="center", va="baseline", linespacing=0.95)
    for i, n in enumerate(names):
        y = FIRST_ROW_Y + i * ROW
        txt(NAME_RIGHT, y, n, ha="right", va="center_baseline")
        for j, a in enumerate(order):
            cls = hp[n][a]
            ax.add_patch(Rectangle((col_x(j), y - SQ / 2), SQ, SQ, facecolor=sf1.FILL[cls], edgecolor="none"))
            txt(col_x(j) + SQ / 2, y, cls, color=sf1.INK[cls], ha="center", va="center_baseline")
        txt(count_x, y, str(sum(v == "h" for v in hp[n].values())), ha="center", va="center_baseline")

    s1.check_fonts()
    s1.assert_no_text_collisions(fig)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(STEM.parent / f"{STEM.name}.{ext}")
    import shrink_png

    png = STEM.with_suffix(".png")
    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)
    print(f"wrote {STEM}.pdf/.svg/.png ({W} x {H} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
