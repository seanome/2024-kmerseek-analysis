#!/usr/bin/env python3
"""Test drawings for Supplementary Fig. 1 (Olga, 2026-12-22). Nothing here replaces a figure.

Olga asked to see the Seanome teals "as an actual heatmap of frequency, maybe make it log
bits", panel d with only the range of k to test, and the three databases as their own panel.

Writes, in figures/ (.svg .pdf .png each):
    sf1_test_a_teal_versions       panel a drawn four ways, side by side at printed size
    sf1_test_abcd_k_range          panels a-d with the new panel d (panel a: version 3)
    sf1_test_three_databases       human, Swiss-Prot and UniRef50 as a panel of their own

Class shares are read from tables/suppfig1_24_values.csv, k to test from
tables/ksizes_to_test_24_alphabets.tsv and the three databases from
tables/suppfig1_kmer_occupancy.tsv. No value is recomputed.

    python scripts/sf1_teal_heatmap.py
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import plot_suppfig1_l as three  # noqa: E402
import pubfig as pf  # noqa: E402

# Pale Aqua, Soft Teal, Ocean Teal, Deep Teal, Dark Marine (seanome-style)
SEANOME_TEALS = ["#D4E6E4", "#89C2BA", "#45B1A8", "#206E82", "#18495A"]
BAR_W, BAR_H = 44.0, 2.0  # colour bar, mm


def luminance(colour) -> float:
    """Relative luminance, WCAG 2."""
    r, g, b = (
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in to_rgb(colour)
    )
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def teal_map() -> LinearSegmentedColormap:
    """The five teals, each placed by its lightness (CIE L*), so equal steps in the value
    are equal steps in lightness."""
    light = [116 * luminance(c) ** (1 / 3) - 16 for c in SEANOME_TEALS]
    stops = [(light[0] - v) / (light[0] - light[-1]) for v in light]
    return LinearSegmentedColormap.from_list(
        "seanome_teal", list(zip(stops, SEANOME_TEALS)), N=512
    )


TEALS = teal_map()


@dataclass
class ShareMap:
    """Colour for a class's share of residues, and the key that explains it."""

    bits: bool  # colour by -log2(share) instead of the share
    dark_is_common: bool
    vmax: float  # top of the colour range: 100% or the bits of the rarest class
    equal_width: bool = False

    @property
    def title(self) -> str:
        if self.equal_width:
            return "Classes; all boxes in a row are\nequally wide"
        return "Classes; width = share of\nSwiss-Prot 2026_03 residues"

    def shade(self, value: float):
        """Colour of a value in the key's units, % or bits."""
        f = value / self.vmax
        # more bits is a rarer class, more % a commoner one
        flip = self.dark_is_common if self.bits else not self.dark_is_common
        return TEALS(1 - f if flip else f)

    def fill_and_ink(self, share: float) -> tuple[str, str]:
        value = -math.log2(share) if self.bits else 100 * share
        s1.check(0 <= value <= self.vmax + 1e-9, f"{value} is outside the colour bar")
        fill = to_hex(self.shade(value))
        ink = max(("black", "white"), key=lambda c: contrast(fill, c))
        s1.check(contrast(fill, ink) >= 4.5, f"letters on {fill} have low contrast")
        return fill, ink

    def draw_key(self, fig, x: float, y: float, w_mm: float, h_mm: float) -> None:
        """Colour bar with its label, top left at x, y (mm)."""

        def text(xx, yy, s, **kw):
            fig.text(xx / w_mm, 1 - yy / h_mm, s, va="top", fontsize=5.5, **kw)

        label = (
            "colour = −log2(share), in bits"
            if self.bits
            else "colour = share of Swiss-Prot residues (%)"
        )
        text(x, y, label)
        top = y + (5.0 if self.bits else 2.8)
        ax = fig.add_axes(
            [x / w_mm, 1 - (top + BAR_H) / h_mm, BAR_W / w_mm, BAR_H / h_mm]
        )
        n = 256
        edges = [self.vmax * i / n for i in range(n + 1)]
        for a, b in zip(
            edges, edges[1:]
        ):  # vector strips: stay editable in Illustrator
            colour = self.shade((a + b) / 2)
            ax.axvspan(a, b, facecolor=colour, edgecolor=colour, lw=0.1)
        ax.set_xlim(0, self.vmax)
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ticks = range(0, int(self.vmax) + 1, 1 if self.bits else 25)
        ax.set_xticks(list(ticks))
        ax.tick_params(axis="x", length=1.5, pad=1, labelsize=5.5)
        if self.bits:  # the same ticks as shares, above the bar
            for b in ticks:
                pct = 100 / 2**b
                xx = x + BAR_W * b / self.vmax
                num = f"{pct:g}" if pct > 5 else f"{pct:.1f}"
                text(xx, top - 2.3, num + ("%" if b == 0 else ""), ha="center")
            text(x + BAR_W + 1.0, top - 2.3, "share")
            text(x + BAR_W + 1.0, top + BAR_H + 0.6, "bits")


def load() -> pl.DataFrame:
    return s1.order_rows(pl.read_csv(REPO / "tables/suppfig1_24_values.csv"))


def versions(t: pl.DataFrame) -> list[tuple[str, ShareMap]]:
    shares = [float(v) for row in t["class_shares"] for v in row.split()]
    most_bits = -math.log2(min(shares))
    print(
        f"{len(shares)} classes: {100 * min(shares):.1f}% to {100 * max(shares):.1f}% of "
        f"residues, {-math.log2(max(shares)):.2f} to {most_bits:.2f} bits"
    )
    return [
        ("1  Share, dark = common", ShareMap(False, True, 100)),
        ("2  Bits, dark = common", ShareMap(True, True, most_bits)),
        ("3  Bits, dark = rare", ShareMap(True, False, most_bits)),
        ("4  As 3, boxes equally wide", ShareMap(True, False, most_bits, True)),
    ]


def draw_versions(t: pl.DataFrame, stem: Path) -> None:
    """Panel a four ways, each at its printed size, on the same rows."""
    lay = s1.LAYOUTS["asbc"]
    left, width, gap, top, bottom = 27.0, lay["cols"]["a"][1], 7.0, 28.0, 9.0
    ys, groups, block = s1.row_positions(t, lay["row"], lay["gap"])
    vs = versions(t)
    w, h = left + len(vs) * width + (len(vs) - 1) * gap + 4, top + block + bottom
    pf.use_style()
    fig = plt.figure(figsize=(w * pf.MM, h * pf.MM))
    fig.set_layout_engine(None)
    for i, (name, share_map) in enumerate(vs):
        x = left + i * (width + gap)
        ax = fig.add_axes([x / w, bottom / h, width / w, block / h])
        ax.set_ylim(block, 0)
        ax.set_xlim(0, 100)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if share_map.equal_width:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlabel("Share of Swiss-Prot residues (%)")
        s1.draw_class_boxes(ax, t, ys, width, lay["bar"], share_map)
        fig.text(x / w, 1 - 1.5 / h, name, va="top", fontsize=7, fontweight="bold")
        fig.text(x / w, 1 - 6.0 / h, share_map.title, va="top", fontsize=6)
        share_map.draw_key(fig, x, 12.6, w, h)
        if i == 0:
            kw = {"transform": ax.get_yaxis_transform(), "ha": "right", "va": "center"}
            for y, alphabet in zip(ys, t["alphabet"]):
                ax.text(-1.2 / width, y, alphabet, fontsize=6, **kw)
            for text, y in groups:
                ax.text(-1.2 / width, y, text, fontsize=5.5, style="italic",
                        color=s1.GROUP_INK, **kw)  # fmt: skip
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.svg/.png ({w:.0f} x {h:.0f} mm)")


def main(out: Path = s1.FIG) -> None:
    mpl.rcParams["svg.hashsalt"] = "sf1_teal_heatmap"
    os.environ["SOURCE_DATE_EPOCH"] = "0"  # same bytes from the same inputs
    t = load()
    draw_versions(t, out / "sf1_test_a_teal_versions")
    s1.draw(t, {}, "pfam", out / "sf1_test_abcd_k_range", panels="asbc",
            share_map=versions(t)[2][1], k_range_only=True)  # fmt: skip
    three.draw(
        out / "sf1_test_three_databases", letter="", human_ink=s1.HUMAN, k_column=False
    )


if __name__ == "__main__":
    main()
