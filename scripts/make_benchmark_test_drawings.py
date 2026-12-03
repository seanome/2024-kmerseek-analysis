"""Draw what each kmerseek benchmark tests, one drawing per benchmark.

Each drawing is meant to become panel a of that benchmark's own figure, so each is saved
as its own file with no panel letter. One more file shows them all together.

Design rules these drawings follow:
- Every mark is labelled where it sits; there is no separate key to look up.
- The prediction is drawn directly above the truth on the same protein, so whether they
  overlap is seen, not read.
- The question each test asks goes in the figure legend, not in the drawing.

Run from the repository root:
    python scripts/make_benchmark_test_drawings.py
Writes figures/benchmark_tests_<name>.{svg,png} and figures/benchmark_tests_all.{svg,png}.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import pubfig as pf  # noqa: E402

KNOWN = pf.OKABE_ITO["blue"]
SEARCH = pf.OKABE_ITO["vermillion"]
TRUE = pf.OKABE_ITO["bluish_green"]
BACKBONE = "#555555"
INK = "#333333"
OVERLAP = "#E4E4E4"
BOX_H = 7
PANEL_MM = (89, 52)
DOTTED = (0, (1.5, 1.5))
# Swiss-Prot proteins per taxonomic level around each benchmark species, counted from the
# flat file.
CLADE_COUNTS = (
    Path(__file__).resolve().parents[1]
    / "data/swissprot_clade_counts/clade_counts_ten_species.json"
)

# SCOPe relations, closest first: one hue, lighter as the relation gets more distant.
SAME_FAMILY, SAME_SUPERFAMILY, SAME_FOLD = "#08519C", "#6BAED6", "#C6DBEF"
FOLD_EDGE = dict(markeredgecolor="#6BAED6", markeredgewidth=0.4)

# Search times, kmerseek PR 162: 1,000 queries against Swiss-Prot (575,748 proteins).
# kmerseek is one measured value; the other two are the ranges over repeated runs.
SEARCH_SECONDS = {
    "kmerseek\n(hp_lehninger2, k = 24)": (9.7, 9.7),
    "MMseqs2": (15, 20),
    "DIAMOND": (65, 80),
}


# ---------------------------------------------------------------- organism drawings


def icon(ax, name, x, y, w, h):
    """A small drawing of an organism, in a box of w by h panel units with its corner at x, y."""
    a = ax.inset_axes([x / 100, y / 100, w / 100, h / 100])
    a.set_xlim(-1, 1)
    a.set_ylim(-1, 1)
    a.set_aspect("equal")
    a.axis("off")
    fill = dict(facecolor=INK, edgecolor="none")
    line = dict(color=INK, solid_capstyle="round")
    if name == "human":
        a.add_patch(Circle((0, 0.72), 0.2, **fill))
        a.plot([0, 0], [0.45, -0.15], lw=2.2, **line)
        a.plot([-0.42, 0, 0.42], [0.05, 0.38, 0.05], lw=1.4, **line)
        a.plot([-0.3, 0, 0.3], [-0.95, -0.15, -0.95], lw=1.6, **line)
    elif name == "mouse":
        a.add_patch(Ellipse((-0.1, -0.2), 1.15, 0.7, **fill))
        a.add_patch(Polygon([(0.3, 0.1), (0.95, -0.25), (0.3, -0.5)], **fill))
        a.add_patch(Circle((0.3, 0.2), 0.2, **fill))
        t = np.linspace(0, 1, 30)
        a.plot(-0.65 - 0.35 * t, -0.3 + 0.55 * t**2, lw=0.9, **line)
    else:
        raise ValueError(f"no drawing for {name}")
    return a


# ---------------------------------------------------------------- shared pieces


def blank(ax, name):
    """Empty panel, 100 by 100 units, with its name at the top left."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(0, 100, name, fontweight="bold", va="top")


def protein(ax, x0, x1, y):
    """A protein: a thin line for the chain."""
    ax.plot([x0, x1], [y, y], color=BACKBONE, lw=1, solid_capstyle="butt", zorder=1)


def label_box(ax, x0, x1, y, kind, h=BOX_H):
    """A labelled region (domain, motif) on a protein line."""
    style = {
        "known": dict(facecolor=KNOWN, edgecolor=KNOWN),
        "true": dict(facecolor=TRUE, edgecolor=TRUE),
        "placed": dict(facecolor="white", edgecolor=SEARCH, linewidth=1.2),
    }[kind]
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, zorder=2, **style))


def wavy(ax, x0, x1, y, color, lw=1.2):
    """A stretch of chain with no fixed shape."""
    t = np.linspace(x0, x1, 80)
    ax.plot(t, y + 2.4 * np.sin((t - x0) * 1.5), color=color, lw=lw, zorder=2)


def kmers(ax, starts, y, width=3.2):
    """Short k-mers found on a protein, drawn as dashes just under its line."""
    for x in starts:
        ax.add_patch(Rectangle((x, y - 1), width, 1.8, color=SEARCH, zorder=3))


def arrow(ax, start, end, color=SEARCH, rad=0.0, lw=1, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=6,
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            zorder=4,
        )
    )


def tick_mark(ax, x, y):
    """A check mark, drawn, because Arial has no such character."""
    ax.plot([x, x + 1.3, x + 3.6], [y, y - 3, y + 4], color=TRUE, lw=1.6, solid_capstyle="round")


def overlap_band(ax, x0, x1, y_top, y_bottom):
    """Grey band joining the predicted region to the true one where the two coincide."""
    ax.add_patch(
        Rectangle(
            (x0, y_bottom), x1 - x0, y_top - y_bottom, facecolor=OVERLAP, edgecolor="none", zorder=0
        )
    )


def verdict(ax, text="correct if they overlap by half or more"):
    ax.text(99, 4, text, ha="right", va="center")
    tick_mark(ax, 99 - 1.32 * len(text) - 5, 4)


# ---------------------------------------------------------------- one drawing per benchmark


def pfam_across_species(ax):
    blank(ax, "Pfam domains across species")
    # Database side, left. The two proteins sit side by side: nothing is aligned.
    icon(ax, "mouse", 0, 58, 9, 16)
    ax.text(4.5, 57, "mouse", ha="center", va="top")
    protein(ax, 11, 43, 66)
    label_box(ax, 20, 34, 66, "known")
    ax.text(27, 72, "known domain", ha="center", va="bottom")
    kmers(ax, [21, 25.5, 30], 59.5)
    # Query side, right: the prediction, and the truth directly under it.
    icon(ax, "human", 50, 56, 7, 20)
    ax.text(53.5, 55, "human", ha="center", va="top")
    protein(ax, 60, 99, 66)
    label_box(ax, 76, 91, 66, "placed")
    ax.text(83.5, 72, "predicted domain", ha="center", va="bottom")
    kmers(ax, [77, 81.5, 86.5], 59.5)
    arrow(ax, (33, 56.5), (78, 56.5), rad=0.3)
    ax.text(55.5, 41, "shared k-mers", ha="center", va="top")
    protein(ax, 60, 99, 26)
    label_box(ax, 79, 93, 26, "true")
    ax.text(86, 20.5, "true domain", ha="center", va="top")
    overlap_band(ax, 79, 91, 62.5, 29.5)
    verdict(ax)


def short_motifs(ax):
    blank(ax, "Short motifs from ELM")
    # Database side: a whole protein of another species. No motif is labelled on it.
    icon(ax, "mouse", 0, 58, 9, 16)
    ax.text(4.5, 57, "mouse", ha="center", va="top")
    protein(ax, 11, 43, 66)
    ax.text(27, 70, "whole protein", ha="center", va="bottom")
    kmers(ax, [21, 25.5, 30], 62)
    # Query side: the region the search matched, and the known motif directly under it.
    icon(ax, "human", 50, 56, 7, 20)
    ax.text(53.5, 55, "human", ha="center", va="top")
    protein(ax, 60, 99, 66)
    label_box(ax, 72, 90, 66, "placed")
    ax.text(81, 72, "matched region", ha="center", va="bottom")
    kmers(ax, [73.5, 78.5, 84], 59.5)
    arrow(ax, (33, 59.5), (74, 56.5), rad=0.3)
    ax.text(55.5, 41, "shared k-mers", ha="center", va="top")
    protein(ax, 60, 99, 26)
    label_box(ax, 80, 82.5, 26, "true")
    overlap_band(ax, 80, 82.5, 62.5, 29.5)
    ax.text(81.2, 20.5, "true motif, 3 to 10 residues", ha="center", va="top")
    verdict(ax, "correct if it covers 80% or more of the motif")


def disordered_regions(ax):
    blank(ax, "DisProt disordered regions")
    protein(ax, 2, 13, 66)
    wavy(ax, 13, 31, 66, KNOWN, lw=1.8)
    protein(ax, 31, 43, 66)
    ax.text(22, 73, "disordered region,\nfunction known", ha="center", va="bottom")
    ax.text(22, 56, "wavy = no fixed shape", ha="center", va="top")
    arrow(ax, (45, 66), (51, 66))
    protein(ax, 55, 68, 66)
    wavy(ax, 68, 86, 66, BACKBONE)
    protein(ax, 86, 99, 66)
    ax.add_patch(
        Rectangle((67, 60.5), 20, 11, facecolor="none", edgecolor=SEARCH, lw=1.2, zorder=3)
    )
    ax.text(77, 73.5, "predicted region", ha="center", va="bottom")
    protein(ax, 55, 69, 26)
    wavy(ax, 69, 85, 26, TRUE, lw=1.8)
    protein(ax, 85, 99, 26)
    ax.text(77, 20.5, "true region", ha="center", va="top")
    overlap_band(ax, 69, 85, 60.5, 29.5)
    verdict(ax, "correct if they overlap")


def scope_ranking(ax):
    blank(ax, "SCOPe40 structure classes")
    dot = dict(marker="o", ls="none", ms=5)
    # Left: SCOPe's groups, one inside the next. A dot's colour says which group it is in.
    groups = [
        ((1, 6, 42, 78), "fold"),
        ((4, 9, 31, 62), "superfamily"),
        ((7, 12, 20, 44), "family"),
    ]
    for (x0, y0, w, h), name in groups:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=2",
                facecolor="none",
                edgecolor=BACKBONE,
                lw=0.7,
            )
        )
        ax.text(x0 + 1.5, y0 + h - 2, name, va="top")
    ax.plot([11.5], [36], marker="*", ms=7, color="black", ls="none")
    ax.text(11.5, 30, "query", ha="center", va="top")
    ax.plot([19, 23, 14, 21], [40, 28, 19, 16], color=SAME_FAMILY, **dot)
    ax.plot([30, 31], [50, 24], color=SAME_SUPERFAMILY, **dot)
    ax.plot([38.5, 39], [66, 22], color=SAME_FOLD, **dot, **FOLD_EDGE)
    ax.plot([47, 48.5, 46.5], [62, 40, 16], marker="x", ms=5, color="black", ls="none")
    ax.text(47.5, 72, "other\nfolds", ha="center", va="bottom")
    # Right: the search's hit list for that query, best hit on the left.
    ax.text(57, 78, "hits for the query, best first", va="bottom")
    xs = np.arange(59, 99, 6)
    kinds = [SAME_FAMILY, SAME_FAMILY, SAME_SUPERFAMILY, SAME_FAMILY, None, SAME_FOLD, SAME_FAMILY]
    for x, c in zip(xs, kinds):
        if c is None:
            ax.plot([x], [68], marker="x", ms=5, color="black", ls="none")
        else:
            ax.plot([x], [68], color=c, **dot, **(FOLD_EDGE if c == SAME_FOLD else {}))
    stop = xs[4]
    ax.plot([stop, stop], [42, 76], color="black", lw=0.6, ls=(0, (2, 2)))
    ax.add_patch(
        Rectangle((stop, 60), 99.5 - stop, 16, facecolor=OVERLAP, edgecolor="none", zorder=0)
    )
    ax.text(stop - 1.5, 52, "counted", ha="right", va="center")
    ax.text(stop + 1.5, 52, "ignored", ha="left", va="center")
    ax.text(stop, 40, "first hit from\nanother fold", ha="center", va="top")
    ax.text(57, 14, "3 of the 4 family members\ncounted: score 0.75", va="top")


def clade_ablation(ax):
    blank(ax, "Swiss-Prot clade ablation")
    counts = json.loads(CLADE_COUNTS.read_text())
    c, total = counts["counts"]["mouse"], counts["entries"]
    ranks = counts["ranks"]
    added = [c[ranks[0]]] + [c[b] - c[a] for a, b in zip(ranks, ranks[1:])]
    groups = ["Mus musculus", "other Mus", "other Muridae", "other Rodentia", "other Mammalia"]
    rows = list(zip(groups, added)) + [("all other organisms", total - c["class"])]
    icon(ax, "mouse", 0, 40, 10, 18)
    ax.text(5, 39, "mouse\nproteins", ha="center", va="top")
    arrow(ax, (11, 48), (17, 48))
    # One column per search, one row per group of organisms. A filled square is in the
    # database for that search; a dotted one has been taken out.
    xs = [74, 79.5, 85, 90.5, 96]
    ys = [62 - 10 * i for i in range(len(rows))]
    ax.text(19, 70, "Swiss-Prot proteins from", va="bottom")
    ax.text(100, 97, "five searches, each taking out more", ha="right", va="top")
    for x, rank in zip(xs, ranks):
        ax.text(x + 2, 69, rank, rotation=90, ha="center", va="bottom")
    for i, ((name, n), y) in enumerate(zip(rows, ys)):
        ax.text(19, y, name, va="center", fontstyle="italic" if i < 2 else "normal")
        ax.text(70, y, f"{n:,}", va="center", ha="right")
        for j, x in enumerate(xs):
            if i <= j:
                style = dict(facecolor="white", edgecolor=KNOWN, lw=0.9, ls=DOTTED)
            else:
                style = dict(facecolor=KNOWN, edgecolor=KNOWN, lw=0.9)
            ax.add_patch(Rectangle((x, y - 3.2), 4, 6.4, **style))
    ax.add_patch(Rectangle((19, -1.2), 4, 6.4, facecolor=KNOWN, edgecolor=KNOWN, lw=0.9))
    ax.text(24.5, 2, "searched", va="center")
    ax.add_patch(
        Rectangle((42, -1.2), 4, 6.4, facecolor="white", edgecolor=KNOWN, lw=0.9, ls=DOTTED)
    )
    ax.text(47.5, 2, "taken out", va="center")


def pfam_added_later(ax):
    blank(ax, "Domains Pfam added later")
    # Time runs down the left side; each row is the state of knowledge in that year.
    arrow(ax, (3, 86), (3, 2), color="black", lw=0.8)
    for y, year, release in [(66, "2020", "Pfam 33.1"), (26, "2026", "Pfam 38.2")]:
        ax.plot([1.5, 4.5], [y, y], color="black", lw=0.8)
        ax.text(6, y, f"{year}\n{release}", va="center", fontweight="bold")
    # 2020: a database protein has the domain, the query has none, and the search is run.
    protein(ax, 22, 46, 66)
    label_box(ax, 28, 40, 66, "known")
    ax.text(34, 72, "known domain", ha="center", va="bottom")
    arrow(ax, (48, 66), (55, 66))
    protein(ax, 58, 99, 66)
    label_box(ax, 74, 89, 66, "placed")
    ax.text(81.5, 72, "predicted domain", ha="center", va="bottom")
    ax.text(58, 59.5, "no domain\nknown yet", va="top")
    # 2026: the same protein, which Pfam has now given a domain.
    protein(ax, 58, 99, 26)
    label_box(ax, 76, 91, 26, "true")
    ax.text(83.5, 20.5, "domain added by Pfam", ha="center", va="top")
    ax.text(56, 26, "same protein", ha="right", va="center")
    overlap_band(ax, 76, 89, 62.5, 29.5)
    verdict(ax, "correct if same family and overlapping")


def speed(ax):
    blank(ax, "Speed")
    plot = ax.inset_axes([0.40, 0.30, 0.52, 0.50])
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
    ax.text(0, 0, "1,000 queries against Swiss-Prot (575,748 proteins)", va="bottom")


DRAWINGS = {
    "scope40_structure_classes": scope_ranking,
    "pfam_domains_across_species": pfam_across_species,
    "short_motifs_elm": short_motifs,
    "disordered_regions_disprot": disordered_regions,
    "swissprot_clade_ablation": clade_ablation,
    "domains_pfam_added_later": pfam_added_later,
    "speed_swissprot": speed,
}


def main():
    pf.use_style()
    w, h = PANEL_MM
    # Fixed axes positions: the drawings are text and patches in 0-100 coordinates, which an
    # automatic layout cannot measure.
    for name, draw in DRAWINGS.items():
        fig = plt.figure(figsize=(w * pf.MM, h * pf.MM))
        draw(fig.add_axes([0.03, 0.04, 0.94, 0.93]))
        pf.save(fig, f"figures/benchmark_tests_{name}")
        plt.close(fig)
    n_rows = (len(DRAWINGS) + 1) // 2
    fig = plt.figure(figsize=((2 * w + 8) * pf.MM, n_rows * (h + 6) * pf.MM))
    for i, draw in enumerate(DRAWINGS.values()):
        row, col = divmod(i, 2)
        bottom = 1 - (row + 1) / n_rows + 0.02
        draw(fig.add_axes([0.02 + col * 0.50, bottom, 0.46, 1 / n_rows - 0.045]))
    pf.save(fig, "figures/benchmark_tests_all")
    plt.close(fig)


if __name__ == "__main__":
    main()
