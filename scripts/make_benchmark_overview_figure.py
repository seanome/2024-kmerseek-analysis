"""Draw the overview figure of what each kmerseek benchmark tests.

Five drawings and one plot. Each drawing shows a query protein, the database protein the
search matched, the label the search placed on the query, and the true label it is scored
against. The plot shows the search times of kmerseek PR 162.

Run from the repository root:
    python scripts/make_benchmark_overview_figure.py
Writes figures/benchmark_overview_what_each_benchmark_tests.{svg,png}.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import pubfig as pf  # noqa: E402

KNOWN = pf.OKABE_ITO["blue"]
SEARCH = pf.OKABE_ITO["vermillion"]
TRUE = pf.OKABE_ITO["bluish_green"]
BACKBONE = "#555555"
BOX_H = 7

# Search times, kmerseek PR 162: 1,000 queries against Swiss-Prot (575,748 proteins).
# kmerseek is one measured value; the other two are the ranges over repeated runs.
SEARCH_SECONDS = {
    "kmerseek\n(hp_lehninger2, k = 24)": (9.7, 9.7),
    "MMseqs2": (15, 20),
    "DIAMOND": (65, 80),
}


def protein(ax, x0, x1, y, name):
    """A protein: a thin line for the chain, its name to the left."""
    ax.plot([x0, x1], [y, y], color=BACKBONE, lw=1, solid_capstyle="butt", zorder=1)
    ax.text(x0 - 2, y, name, ha="right", va="center")


def label_box(ax, x0, x1, y, kind):
    """A labelled region (domain, motif) on a protein line."""
    style = {
        "known": dict(facecolor=KNOWN, edgecolor=KNOWN),
        "true": dict(facecolor=TRUE, edgecolor=TRUE),
        "placed": dict(facecolor="white", edgecolor=SEARCH, linewidth=1.2),
    }[kind]
    ax.add_patch(Rectangle((x0, y - BOX_H / 2), x1 - x0, BOX_H, zorder=2, **style))


def matched(ax, x0, x1, y_top, y_bottom):
    """The stretch the search matched: a bar under each of the two proteins."""
    for y in (y_top, y_bottom):
        ax.add_patch(Rectangle((x0, y - BOX_H / 2 - 3.5), x1 - x0, 2, color=SEARCH, zorder=2))


def header(ax, name, question):
    ax.text(0, 100, name, fontweight="bold", va="top")
    ax.text(0, 91, question, va="top")


def footer(ax, text):
    ax.text(0, 0, text, va="bottom")


def blank(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")


def transfer_panel(ax, db_name, box, footer_text, name, question):
    """Database protein on top, query below, the truth on a third line."""
    blank(ax)
    header(ax, name, question)
    x0, x1 = 38, 98
    protein(ax, x0, x1, 64, db_name)
    label_box(ax, *box, 64, "known")
    matched(ax, box[0] - 3, box[1] + 5, 64, 44)
    protein(ax, x0, x1, 44, "human query,\nas searched")
    label_box(ax, box[0] - 3, box[1] + 5, 44, "placed")
    protein(ax, x0, x1, 24, "human query,\nthe answer")
    label_box(ax, box[0] + 2, box[1] + 3, 24, "true")
    footer(ax, footer_text)


def scope_panel(ax):
    blank(ax)
    header(
        ax,
        "SCOPe40 structure classes",
        "Do proteins of the query's family rank above\nthe first protein of another fold?",
    )
    protein(ax, 34, 60, 68, "query domain")
    label_box(ax, 34, 60, 68, "true")
    ax.text(62, 68, "family known,\nhidden", va="center")
    rows = [
        (52, "hit 1", "same family", True),
        (40, "hit 2", "same family", True),
        (28, "hit 3", "another fold", False),
        (16, "hit 4", "same family", True),
    ]
    for y, hit, cls, counted in rows:
        protein(ax, 34, 56, y, hit)
        label_box(ax, 34, 56, y, "known")
        ax.text(
            58,
            y,
            f"{cls}: "
            + (
                "counted"
                if counted and y > 28
                else "counting stops" if not counted else "not counted"
            ),
            va="center",
        )
    footer(ax, "Every SCOPe40 domain against all the others")


def dark_panel(ax):
    blank(ax)
    header(
        ax,
        "Proteins other tools find nothing for",
        "With the query's close relatives removed, does\nkmerseek match a protein with a known domain?",
    )
    protein(ax, 38, 98, 62, "mammal protein")
    label_box(ax, 52, 76, 62, "known")
    ax.plot([38, 98], [59, 65], color="black", lw=1, zorder=3)
    ax.plot([38, 98], [65, 59], color="black", lw=1, zorder=3)
    ax.text(98, 68, "crossed out: removed from the database", ha="right", va="bottom")
    protein(ax, 38, 98, 43, "fly protein")
    label_box(ax, 52, 76, 43, "known")
    matched(ax, 50, 80, 43, 24)
    protein(ax, 38, 98, 24, "human query")
    label_box(ax, 50, 80, 24, "placed")
    footer(
        ax,
        "Whole proteome against Swiss-Prot without the\nquery's own class (human: without mammals)",
    )


def time_split_panel(ax):
    blank(ax)
    header(
        ax,
        "Domains Pfam added later",
        "Would a search in 2020 have placed a domain\nthat Pfam only described by 2026?",
    )
    protein(ax, 38, 98, 66, "protein in\nPfam 33.1 (2020)")
    label_box(ax, 50, 72, 66, "known")
    matched(ax, 48, 76, 66, 46)
    protein(ax, 38, 98, 46, "query, 2020:\nno domain there")
    label_box(ax, 48, 76, 46, "placed")
    protein(ax, 38, 98, 26, "same query in\nPfam 38.2 (2026)")
    label_box(ax, 51, 75, 26, "true")
    footer(ax, "Only the 2020 release is searched;\nthe 2026 release is the answer")


def speed_panel(ax):
    blank(ax)
    header(ax, "Speed", "How long does the same search take in each tool?")
    plot = ax.inset_axes([0.40, 0.24, 0.52, 0.46])
    names = list(SEARCH_SECONDS)
    for i, n in enumerate(names):
        lo, hi = SEARCH_SECONDS[n]
        plot.plot([lo, hi], [i, i], color="black", lw=1)
        plot.plot([lo, hi], [i, i], "o", color="black", ms=3)
        plot.text(hi + 8, i, f"{lo:g} s" if lo == hi else f"{lo:g} to {hi:g} s", va="center")
    plot.set_yticks(range(len(names)), names)
    plot.set_ylim(len(names) - 0.5, -0.5)
    plot.set_xlim(0, 125)
    plot.set_xticks([0, 20, 40, 60, 80])
    plot.set_xlabel("Search time (s); lower is faster")
    footer(ax, "1,000 queries against Swiss-Prot (575,748 proteins)")


def main():
    pf.use_style()
    # Fixed axes positions: the drawings are text and patches in 0-100 coordinates, which
    # an automatic layout cannot measure.
    fig = plt.figure(figsize=(pf.TWO_COLUMN_MM * pf.MM, 125 * pf.MM))
    lefts, bottoms = (0.015, 0.35, 0.685), (0.50, 0.02)
    axs = np.array([[fig.add_axes([x, y, 0.30, 0.41]) for x in lefts] for y in bottoms])
    transfer_panel(
        axs[0, 0],
        "mouse protein",
        (50, 72),
        "998 human proteins against 9 species.\nRight if placed and true domain overlap by\nhalf or more of their combined length",
        "Pfam domains across species",
        "Does a match copy a domain onto the right\nresidues of the query?",
    )
    transfer_panel(
        axs[0, 1],
        "protein with a\nknown motif",
        (60, 65),
        "ELM motifs (3 to 10 residues) and DisProt\ndisordered regions, scored the same way",
        "Short motifs and disordered regions",
        "Does it still work when the label is short\nor the region has no fixed structure?",
    )
    scope_panel(axs[0, 2])
    dark_panel(axs[1, 0])
    time_split_panel(axs[1, 1])
    speed_panel(axs[1, 2])
    for ax, letter in zip(axs.flat, "abcdef"):
        pf.panel_label(ax, letter, dx_pt=-2, dy_pt=4)
    handles = [
        Line2D([], [], color=BACKBONE, lw=1, label="protein"),
        Patch(facecolor=KNOWN, edgecolor=KNOWN, label="label known in the database"),
        Patch(facecolor=SEARCH, edgecolor=SEARCH, label="stretch the search matched"),
        Patch(
            facecolor="white",
            edgecolor=SEARCH,
            linewidth=1.2,
            label="label the search placed on the query",
        ),
        Patch(facecolor=TRUE, edgecolor=TRUE, label="true label, hidden from the search"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    pf.save(fig, "figures/benchmark_overview_what_each_benchmark_tests")
    plt.close(fig)


if __name__ == "__main__":
    main()
