#!/usr/bin/env python3
"""Panel a of Supplementary Fig. 2: what Cohen's κ (kappa) measures, as two bars.

κ is the share of the possible agreement above chance that was reached:

    κ = (observed − chance) / (100 − chance)

with observed and chance agreement in percent of aligned positions, each a mean over the pairs.
A bar is 100% of the aligned positions. Light grey, at half height, is the agreement expected by
chance, the colour is agreement beyond chance, and white is positions that did not agree. The
bracket runs from chance to 100, the number κ divides by.

Figure 1b draws the same pairs. Olga asked for this version, with its named percentages and its
labelled bracket, in the supplement on 2026-12-24; its wording, colours and sizes are hers. Each
mark has an id in the SVG, which tests/test_suppfig_legends.py uses to compare it with the table.

Input: tables/sf1_pfam_class_agreement_by_identity.csv, the pairs above 20% and up to 30% identity.

    python scripts/plot_suppfig2_kappa_explained.py
        writes figures/suppfig2_kappa_explained.{svg,pdf,png}
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # same size on every machine (see plot_suppfig1_24.py)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

check = s1.check
BY_IDENTITY = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
STEM = REPO / "figures/suppfig2_kappa_explained"
BIN = "(0.2, 0.3]"  # the pairs of Figure 1b

HP, AA = "hp_lehninger2", "protein20"
LABELS = {HP: "HP", AA: "amino acids"}
COLOUR = {HP: "#C4A5B5", AA: "#152d40"}  # Figure 1's colours
CHANCE = "#D3D7DA"  # agreement expected by chance (Olga, 2026-12-24: a lighter grey)
OUTLINE = "#9AA0A6"  # outline of the white part
BRACKET = "black"
BAR_H, ROW_STEP = 0.42, 1.3  # on the y axis; the step leaves room for the bracket

# Inches. The drawing is 3.5 wide; the panel letter stands in a margin to its left.
W, H, LETTER_W = 3.5, 2.2, 0.475
# The values Olga gave on 2026-12-24, as (value, decimals). Nothing is drawn if one differs.
KNOWN = {
    HP: {"n_pairs": (37_085, 0), "observed": (70.4, 1), "chance": (51.1, 1), "gap": (19.3, 1),
         "possible": (48.9, 1), "kappa": (0.39, 2), "kappa_mean_of_pairs": (0.394, 3)},
    AA: {"n_pairs": (37_085, 0), "possible": (93.3, 1), "kappa_mean_of_pairs": (0.199, 3)},
}  # fmt: skip


def read_bars() -> dict[str, dict]:
    """The lengths of both bars, in percent of aligned positions, and κ."""
    with BY_IDENTITY.open(encoding="utf-8", newline="") as f:
        rows = {r["alphabet"]: r for r in csv.DictReader(f) if r["identity_bin"] == BIN}
    bars = {}
    for a in (HP, AA):
        observed, chance = (
            100 * float(rows[a][f"{x}_agreement"]) for x in ("observed", "chance")
        )
        bars[a] = {
            "n_pairs": int(rows[a]["n_pairs"]),
            "observed": observed,
            "chance": chance,
            "gap": observed - chance,
            "possible": 100 - chance,
            "kappa": (observed - chance) / (100 - chance),
            "kappa_mean_of_pairs": float(rows[a]["kappa"]),
        }
        for name, (value, decimals) in KNOWN[a].items():
            got = round(bars[a][name], decimals)
            check(got == value, f"{a} {name} is {got}, not {value}")
    return bars


def draw(bars: dict[str, dict]) -> plt.Figure:
    """κ as the filled share of the bar to the right of chance, for HP and amino acids."""
    pf.use_style()
    w = LETTER_W + W
    fig = plt.figure(figsize=(w, H))

    def x_of(share: float) -> float:
        """A place along the 3.5 inch drawing, as a share of the figure's width."""
        return (LETTER_W + share * W) / w

    ax = fig.add_axes([x_of(0.165), 0.16, 0.505 * W / w, 0.56])
    fig.text(0.155 / w, 0.978, "a", fontsize=8, fontweight="bold", va="top")
    fig.text(
        x_of(0.012),
        0.978,
        "κ is the share of possible agreement above chance that was reached",
        va="top",
    )
    fig.text(
        x_of(0.012),
        0.901,
        f"Pfam-A 38.2 seed pairs at >20% to 30% identity (n = {bars[HP]['n_pairs']:,})",
        fontsize=6,
        va="top",
    )
    outline = {"facecolor": "white", "edgecolor": OUTLINE, "linewidth": 0.5}
    # "agree beyond chance" has two squares, one in each bar's colour (Olga, 2026-12-24).
    fig.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=CHANCE),
            tuple(Rectangle((0, 0), 1, 1, facecolor=COLOUR[a]) for a in (HP, AA)),
            Rectangle((0, 0), 1, 1, **outline),
        ],
        labels=["agree by chance", "agree beyond chance", "did not agree"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="upper left",
        bbox_to_anchor=(x_of(0.012), 0.832),
        ncols=3,
        borderaxespad=0,
        borderpad=0,
    )
    for y, a in ((ROW_STEP, HP), (0, AA)):
        v = bars[a]
        # Chance is drawn at half height (Olga, 2026-12-24).
        ax.barh(y, v["chance"], BAR_H / 2, color=CHANCE, linewidth=0)[0].set_gid(
            f"chance-{a}"
        )
        # The colour lies over the outline, so its length is exact.
        ax.barh(
            y, v["gap"], BAR_H, left=v["chance"], color=COLOUR[a], linewidth=0, zorder=2
        )[0].set_gid(f"beyond-{a}")
        ax.barh(
            y, 100 - v["observed"], BAR_H, left=v["observed"], clip_on=False, **outline
        )[0].set_gid(f"rest-{a}")
        # The chance label ends where chance ends; the observed label starts where observed
        # agreement ends. They cannot collide, however close the two values are.
        y_text = y - BAR_H / 2 - 0.05
        for x, words, ha, gid in (
            (v["chance"], f"{v['chance']:.1f}% by chance", "right", "chance"),
            (v["observed"], f"{v['observed']:.1f}% observed", "left", "observed"),
        ):
            ax.text(x, y_text, words, fontsize=5.5, ha=ha, va="top",
                    gid=f"{gid}-label-{a}")  # fmt: skip
        # Bracket from chance to 100: the number κ divides by.
        y_line, tick = y - BAR_H / 2 - 0.33, 0.06
        ax.plot(
            [v["chance"], v["chance"], 100, 100],
            [y_line + tick, y_line, y_line, y_line + tick],
            color=BRACKET,
            linewidth=0.5,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            clip_on=False,
            gid=f"bracket-{a}",
        )
        ax.text(
            (v["chance"] + 100) / 2,
            y_line - 0.04,
            f"{v['possible']:.1f} points possible above chance",
            fontsize=5.5,
            ha="center",
            va="top",
            gid=f"bracket-label-{a}",
        )
        ax.text(-3, y, LABELS[a], fontsize=6, ha="right", va="center")
        ax.text(
            103,
            y,
            f"κ = {v['gap']:.1f} / {v['possible']:.1f} = {v['kappa']:.2f}",
            fontsize=6,
            va="center",
            gid=f"kappa-label-{a}",
        )
        check(
            f"{v['kappa']:.2f}" == f"{v['kappa_mean_of_pairs']:.2f}",
            f"{a}: κ from the means and the mean κ of the pairs print differently",
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.85, ROW_STEP + 0.3)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Aligned positions (%)")
    return fig


def text_on_marks(fig) -> list[str]:
    """Text that lies on a bar, a bracket, a square of the key or the axis line."""
    fig.canvas.draw()
    ax = fig.axes[0]
    # findobj, because the two-colour entry of the key holds two squares
    squares = fig.legends[0].findobj(Rectangle)
    check(len(squares) == 4, f"expected 4 squares in the key, found {len(squares)}")
    check(len(ax.lines) == 2, f"expected 2 brackets, found {len(ax.lines)}")
    marks = [p.get_window_extent() for p in [*ax.patches, *squares, *ax.lines]]
    marks.append(
        mpl.transforms.Bbox.from_extents(
            ax.bbox.x0, ax.bbox.y0 - 1, ax.bbox.x1, ax.bbox.y0 + 1
        )
    )
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text()]
    return [
        t.get_text()
        for t in texts
        if any(t.get_window_extent().overlaps(m) for m in marks)
    ]


def main() -> None:
    bars = read_bars()
    fig = draw(bars)
    s1.assert_no_text_collisions(fig)
    check(not text_on_marks(fig), f"text on a mark: {text_on_marks(fig)}")
    s1.save(fig, STEM)
    print(f"wrote {STEM}.svg/.pdf/.png ({LETTER_W + W} x {H} inches)")
    for a, v in bars.items():
        print(a, {name: round(x, 4) for name, x in v.items()})


if __name__ == "__main__":
    main()
