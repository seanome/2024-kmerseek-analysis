"""Colours of Supplementary Fig. 1a: a class of amino acids by its share of residues.

The value is -log2(share), in bits: a class with half of all residues is 1 bit, a quarter
is 2 bits. Dark is rare. Olga picked this from four versions on 2026-12-22 (PR 280, commit
93ab5589 has all four). Used by scripts/plot_suppfig1_24.py.
"""

from __future__ import annotations

import math

from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

# Pale Aqua, Soft Teal, Ocean Teal, Deep Teal, Dark Marine (seanome-style)
SEANOME_TEALS = ["#D4E6E4", "#89C2BA", "#45B1A8", "#206E82", "#18495A"]
# Ocean Teal, the darkest teal on which black letters read easily, sits at this many bits:
# a share of 3.8%. In protein20 only C, H, M, W and Y are rarer.
OCEAN_TEAL_BITS = 4.7
# Deep Teal sits here, so that H and M (2.3% and 2.4%) are dark enough for white letters
# and Y (2.9%) is light enough for black ones: a contrast ratio of 4.5:1
# or more, which the web accessibility guidelines (WCAG 2) ask of small text.
DEEP_TEAL_BITS = 5.6
BAR_W, BAR_H = 44.0, 2.0  # colour bar, mm


def luminance(colour) -> float:
    """Brightness from 0 (black) to 1 (white), by the formula of WCAG 2."""
    r, g, b = (
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in to_rgb(colour)
    )
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def lightness(colour) -> float:
    """How light a colour looks, 0 black to 100 white: CIE L* (every teal is above the formula's dark end)."""
    return 116 * luminance(colour) ** (1 / 3) - 16


def contrast(a, b) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class ShareColours:
    """Fill and letter colour for a class, and the colour bar that explains them."""

    def __init__(self, shares: list[float]):
        if not 0 < min(shares) < 2**-DEEP_TEAL_BITS:
            raise SystemExit(
                f"STOP: the rarest class has a share of {min(shares):.4f}; the colour "
                f"stops need one above 0 and below {2**-DEEP_TEAL_BITS:.4f}"
            )
        self.max_bits = -math.log2(min(shares))  # the rarest class
        light = [lightness(c) for c in SEANOME_TEALS]
        middle = OCEAN_TEAL_BITS / self.max_bits
        # Lightness falls evenly from Pale Aqua to Ocean Teal, then faster to Dark Marine.
        stops = [
            0.0,
            middle * (light[0] - light[1]) / (light[0] - light[2]),
            middle,
            DEEP_TEAL_BITS / self.max_bits,
            1.0,
        ]
        self.cmap = LinearSegmentedColormap.from_list(
            "seanome_teal", list(zip(stops, SEANOME_TEALS)), N=512
        )

    def shade(self, bits: float) -> str:
        return to_hex(self.cmap(bits / self.max_bits))

    def fill_and_ink(self, share: float) -> tuple[str, str]:
        fill = self.shade(-math.log2(share))
        # The better of black and white is at least 4.58:1 on any colour.
        return fill, max(("black", "white"), key=lambda c: contrast(fill, c))

    def draw_key(self, fig, x: float, y: float, w_mm: float, h_mm: float) -> float:
        """Colour bar with its label, top left at x, y (mm). Returns its lower end (mm)."""

        def text(xx, yy, s, **kw):
            fig.text(xx / w_mm, 1 - yy / h_mm, s, va="top", fontsize=5.5, **kw)

        text(x, y, "colour = −log2(share), in bits; dark = rare")
        top = y + 5.0
        ax = fig.add_axes(
            [x / w_mm, 1 - (top + BAR_H) / h_mm, BAR_W / w_mm, BAR_H / h_mm]
        )
        n = 256
        for i in range(n):  # vector strips: stay editable in Illustrator
            a, b = self.max_bits * i / n, self.max_bits * (i + 1) / n
            colour = self.shade((a + b) / 2)
            # each strip runs to the end of the bar, under the next, so no seams show
            ax.axvspan(a, self.max_bits, facecolor=colour, lw=0)
        ax.set_xlim(0, self.max_bits)
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ticks = range(int(self.max_bits) + 1)
        ax.set_xticks(list(ticks))
        ax.tick_params(axis="x", length=1.5, pad=1, labelsize=5.5)
        for bits in ticks:  # the same ticks as shares, above the bar
            pct = 100 / 2**bits
            num = f"{pct:g}" if pct > 5 else f"{pct:.1f}"
            text(
                x + BAR_W * bits / self.max_bits,
                top - 2.3,
                num + ("%" if bits == 0 else ""),
                ha="center",
            )
        text(x + BAR_W + 1.0, top - 2.3, "share")
        text(x + BAR_W + 1.0, top + BAR_H + 0.6, "bits")
        return top + BAR_H + 2.7  # under the tick numbers
