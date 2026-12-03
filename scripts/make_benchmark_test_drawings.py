"""Draw what each kmerseek benchmark tests, one drawing per benchmark.

Each drawing is meant to become panel a of that benchmark's own figure, so each is saved
as its own file with its own key and no panel letter. One more file shows all six
together, for looking at them side by side.

Run from the repository root:
    python scripts/make_benchmark_test_drawings.py
Writes figures/benchmark_tests_<name>.{svg,png} and figures/benchmark_tests_all.{svg,png}.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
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
BOX_H = 7
PANEL_MM = (89, 64)
DOTTED = (0, (1.5, 1.5))
# Swiss-Prot proteins per taxonomic level around human and mouse, counted from the flat file.
CLADE_COUNTS = (
    Path(__file__).resolve().parents[1]
    / "data/swissprot_clade_counts/human_mouse_clade_counts.json"
)

# SCOPe relations, closest first: one hue, lighter as the relation gets more distant.
SAME_FAMILY, SAME_SUPERFAMILY, SAME_FOLD = "#08519C", "#6BAED6", "#C6DBEF"
FOLD_EDGE = dict(markeredgecolor="#6BAED6", markeredgewidth=0.4)

NINE_SPECIES = [
    "mouse",
    "chicken",
    "zebrafish",
    "ciona",
    "fly",
    "worm",
    "yeast",
    "arabidopsis",
    "ecoli",
]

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
    elif name == "chicken":
        a.add_patch(Ellipse((-0.1, -0.1), 1.0, 0.75, **fill))
        a.add_patch(Circle((0.45, 0.5), 0.22, **fill))
        a.add_patch(Polygon([(0.62, 0.55), (0.95, 0.45), (0.62, 0.38)], **fill))
        a.add_patch(Polygon([(-0.5, 0.05), (-0.95, 0.55), (-0.35, 0.25)], **fill))
        a.plot([-0.15, -0.15], [-0.4, -0.95], lw=0.9, **line)
        a.plot([0.1, 0.1], [-0.4, -0.95], lw=0.9, **line)
    elif name == "zebrafish":
        a.add_patch(Ellipse((0.15, 0), 1.3, 0.55, **fill))
        a.add_patch(Polygon([(-0.4, 0), (-0.95, 0.4), (-0.95, -0.4)], **fill))
    elif name == "ciona":
        a.add_patch(Ellipse((0, -0.2), 0.8, 1.4, **fill))
        a.add_patch(Rectangle((-0.35, 0.3), 0.25, 0.6, **fill))
        a.add_patch(Rectangle((0.15, 0.2), 0.25, 0.5, **fill))
    elif name == "fly":
        a.add_patch(Ellipse((0, -0.1), 0.45, 1.1, **fill))
        a.add_patch(Circle((0, 0.6), 0.22, **fill))
        wing = dict(facecolor="none", edgecolor=INK, linewidth=0.8)
        a.add_patch(Ellipse((-0.5, 0.0), 0.9, 0.35, angle=-35, **wing))
        a.add_patch(Ellipse((0.5, 0.0), 0.9, 0.35, angle=35, **wing))
    elif name == "worm":
        t = np.linspace(-0.9, 0.9, 60)
        a.plot(t, 0.35 * np.sin(4.2 * t), lw=2, **line)
    elif name == "yeast":
        a.add_patch(Circle((-0.15, -0.15), 0.6, **fill))
        a.add_patch(Circle((0.5, 0.5), 0.3, **fill))
    elif name == "arabidopsis":
        a.plot([0, 0], [-0.6, 0.7], lw=1, **line)
        for ang in (0, 60, 120, 180):
            r = np.deg2rad(ang)
            centre = (0.42 * np.cos(r), -0.6 + 0.16 * np.sin(r))
            a.add_patch(Ellipse(centre, 0.75, 0.24, angle=ang, **fill))
        a.add_patch(Circle((0, 0.78), 0.16, **fill))
    elif name == "ecoli":
        a.add_patch(FancyBboxPatch((-0.45, -0.22), 0.9, 0.44, boxstyle="round,pad=0.2", **fill))
        t = np.linspace(0, 1, 40)
        a.plot(-0.65 - 0.3 * t, 0.12 * np.sin(14 * t), lw=0.7, **line)
    else:
        raise ValueError(f"no drawing for {name}")
    return a


# ---------------------------------------------------------------- shared pieces


def protein(ax, x0, x1, y):
    """A protein: a thin line for the chain."""
    ax.plot([x0, x1], [y, y], color=BACKBONE, lw=1, solid_capstyle="butt", zorder=1)


def label_box(ax, x0, x1, y, kind, h=BOX_H):
    """A labelled region (domain, motif) on a protein line."""
    style = {
        "known": dict(facecolor=KNOWN, edgecolor=KNOWN),
        "true": dict(facecolor=TRUE, edgecolor=TRUE),
        "placed": dict(facecolor="white", edgecolor=SEARCH, linewidth=1.2),
        "removed": dict(facecolor="white", edgecolor=KNOWN, linewidth=0.9, linestyle=DOTTED),
    }[kind]
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, zorder=2, **style))


def kmers(ax, starts, y, width=3.2):
    """Short k-mers found on a protein, drawn as dashes just under its line."""
    for x in starts:
        ax.add_patch(Rectangle((x, y - 1), width, 1.6, color=SEARCH, zorder=3))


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


def blank(ax, name, question, handles, ncol=2):
    """Empty panel with its name, its question and its key, in that order from the top."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(0, 100, name, fontweight="bold", va="top")
    ax.text(0, 93, question, va="top")
    if handles:
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(-0.01, 0.82),
            ncol=ncol,
            frameon=False,
            borderpad=0,
            handlelength=1.4,
            columnspacing=1.2,
            labelspacing=0.25,
        )


def key(kind):
    return {
        "protein": Line2D([], [], color=BACKBONE, lw=1, label="protein"),
        "known": Patch(facecolor=KNOWN, edgecolor=KNOWN, label="domain known in the database"),
        "kmer": Patch(facecolor=SEARCH, edgecolor=SEARCH, label="k-mer found in both proteins"),
        "placed": Patch(
            facecolor="white", edgecolor=SEARCH, linewidth=1.2, label="domain the search placed"
        ),
        "true": Patch(facecolor=TRUE, edgecolor=TRUE, label="true domain, hidden from the search"),
    }[kind]


# ---------------------------------------------------------------- one drawing per benchmark


def pfam_across_species(ax):
    blank(
        ax,
        "Pfam domains across species",
        "Do k-mers shared with a protein of another species put its domain\n"
        "on the right residues of the human protein?",
        [key("known"), key("kmer"), key("placed"), key("true")],
    )
    # The two proteins sit side by side, not one above the other: nothing is aligned.
    icon(ax, "mouse", 0, 38, 9, 14)
    ax.text(10, 52, "mouse protein", va="bottom")
    protein(ax, 10, 44, 45)
    label_box(ax, 20, 34, 45, "known")
    kmers(ax, [21, 25.5, 30], 38.5)
    icon(ax, "human", 52, 36, 7, 18)
    ax.text(60, 52, "human protein", va="bottom")
    protein(ax, 60, 99, 45)
    label_box(ax, 77, 92, 45, "placed")
    kmers(ax, [78, 82.5, 87.5], 38.5)
    arrow(ax, (33, 35), (79, 35), rad=0.25)
    ax.text(56, 25, "the same k-mers", ha="center", va="top")
    protein(ax, 64, 99, 13)
    label_box(ax, 80, 94, 13, "true")
    ax.text(62, 13, "the answer", ha="right", va="center")
    ax.text(99, 5, "right if the two boxes overlap by half or more", ha="right", va="top")
    ax.text(0, 20, "one species at a time:", va="bottom")
    for i, sp in enumerate(NINE_SPECIES):
        icon(ax, sp, i * 4.6, 8, 4.2, 11)


def wavy(ax, x0, x1, y, color, lw=1.2):
    """A stretch of chain with no fixed shape."""
    t = np.linspace(x0, x1, 80)
    ax.plot(t, y + 2.2 * np.sin((t - x0) * 1.5), color=color, lw=lw, zorder=2)


def label_keys(noun):
    return [
        Patch(facecolor=KNOWN, edgecolor=KNOWN, label=f"{noun} known in the database"),
        Patch(
            facecolor="white", edgecolor=SEARCH, linewidth=1.2, label=f"{noun} the search placed"
        ),
        Patch(facecolor=TRUE, edgecolor=TRUE, label=f"true {noun}, hidden from the search"),
    ]


def short_motifs(ax):
    blank(
        ax,
        "Short linear motifs (ELM)",
        "Can a motif only a few residues long be moved to\n"
        "the matching protein of another species?",
        label_keys("motif"),
    )
    icon(ax, "human", 0, 36, 7, 18)
    ax.text(8, 53, "human protein", va="bottom")
    protein(ax, 8, 46, 45)
    label_box(ax, 26, 28.5, 45, "known")
    # The motif again, enlarged, so its size in residues can be read.
    ax.add_patch(Rectangle((14, 18), 26, 12, facecolor="white", edgecolor=KNOWN, lw=0.9))
    for x_small, x_big in [(26, 14), (28.5, 40)]:
        ax.plot([x_small, x_big], [41.5, 30], color=BACKBONE, lw=0.4)
    ax.text(27, 24, "K E N", ha="center", va="center", family="monospace")
    ax.text(27, 16, "3 to 10 residues,\ne.g. the KEN box", ha="center", va="top")
    arrow(ax, (47, 45), (53, 45))
    icon(ax, "mouse", 54, 38, 8, 14)
    ax.text(63, 53, "mouse protein", va="bottom")
    protein(ax, 63, 99, 45)
    label_box(ax, 80, 83.5, 45, "placed")
    protein(ax, 63, 99, 24)
    label_box(ax, 80.5, 83, 24, "true", h=5)
    ax.text(63, 29, "the answer", va="bottom")
    ax.text(99, 12, "right if the two overlap", ha="right", va="top")


def disordered_regions(ax):
    blank(
        ax,
        "Disordered regions (DisProt)",
        "Can a function label be moved onto a region with no\n"
        "fixed shape, where there is no structure to match?",
        label_keys("label"),
    )
    ax.text(2, 53, "protein in DisProt", va="bottom")
    protein(ax, 2, 14, 45)
    wavy(ax, 14, 32, 45, KNOWN, lw=1.8)
    protein(ax, 32, 44, 45)
    arrow(ax, (47, 45), (53, 45))
    ax.text(57, 53, "related protein", va="bottom")
    protein(ax, 57, 68, 45)
    wavy(ax, 68, 86, 45, BACKBONE)
    protein(ax, 86, 99, 45)
    ax.add_patch(Rectangle((67, 40), 20, 10, facecolor="none", edgecolor=SEARCH, lw=1.2, zorder=3))
    ax.text(57, 29, "the answer", va="bottom")
    protein(ax, 57, 69, 22)
    wavy(ax, 69, 85, 22, TRUE, lw=1.8)
    protein(ax, 85, 99, 22)
    wavy(ax, 2, 12, 22, BACKBONE)
    ax.text(14, 22, "wavy line: a stretch with\nno fixed shape", va="center")
    ax.text(99, 10, "right if the two overlap", ha="right", va="top")


def scope_ranking(ax):
    dot = dict(marker="o", ls="none", ms=5)
    handles = [
        Line2D([], [], marker="*", ls="none", ms=7, color="black", label="query domain"),
        Line2D([], [], color=SAME_FAMILY, label="same family", **dot),
        Line2D([], [], color=SAME_SUPERFAMILY, label="same superfamily", **dot),
        Line2D([], [], color=SAME_FOLD, label="same fold", **dot, **FOLD_EDGE),
        Line2D([], [], marker="x", ls="none", ms=5, color="black", label="another fold"),
    ]
    blank(
        ax,
        "SCOPe40: domains sorted by structure",
        "How many of the query's own family does the search list\n"
        "before its first hit from a different fold?",
        handles,
        ncol=3,
    )
    # Left: where the domains sit in SCOPe's classification, one group inside the next.
    groups = [((1, 2, 40, 60), "fold"), ((4, 5, 30, 47), "superfamily"), ((7, 8, 20, 32), "family")]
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
        ax.text(x0 + 1.5, y0 + h - 1.5, name, va="top")
    ax.plot([12], [26], marker="*", ms=7, color="black", ls="none")
    ax.plot([19, 23, 12, 19], [28, 20, 15, 12], color=SAME_FAMILY, **dot)
    ax.plot([30, 31], [38, 20], color=SAME_SUPERFAMILY, **dot)
    ax.plot([37, 38], [50, 18], color=SAME_FOLD, **dot, **FOLD_EDGE)
    ax.plot([46, 47, 45], [48, 28, 10], marker="x", ms=5, color="black", ls="none")
    # Right: the search's hit list for that query, best hit on the left.
    ax.text(54, 58, "the search's hits, best first", va="bottom")
    xs = np.arange(56, 99, 6)
    kinds = [SAME_FAMILY, SAME_FAMILY, SAME_SUPERFAMILY, SAME_FAMILY, None, SAME_FOLD, SAME_FAMILY]
    for x, c in zip(xs, kinds):
        if c is None:
            ax.plot([x], [50], marker="x", ms=5, color="black", ls="none")
        else:
            ax.plot([x], [50], color=c, **dot, **(FOLD_EDGE if c == SAME_FOLD else {}))
    arrow(ax, (54, 43), (99, 43), color=BACKBONE, lw=0.6)
    ax.text(54, 41, "1st", va="top")
    ax.text(99, 41, "7th", va="top", ha="right")
    stop = xs[4]
    ax.plot([stop, stop], [27, 56], color="black", lw=0.6, ls=(0, (2, 2)))
    ax.text(stop - 1.5, 29, "counted", ha="right", va="bottom")
    ax.text(stop + 1.5, 29, "not counted", ha="left", va="bottom")
    ax.text(
        54,
        21,
        "Family score for this query: 3 of its\n4 family members come before the\n"
        "first other fold, so 0.75",
        va="top",
    )


def dark_proteins(ax):
    handles = [
        key("known"),
        Patch(
            facecolor="white",
            edgecolor=KNOWN,
            linewidth=0.9,
            linestyle=DOTTED,
            label="taken out of the database",
        ),
    ]
    blank(
        ax,
        "Proteins other tools find nothing for",
        "With the query's close relatives taken out of the database,\n"
        "does kmerseek still match a protein with a known domain?",
        handles,
    )
    icon(ax, "mouse", 0, 34, 8, 12)
    ax.text(9, 46, "mouse protein", va="bottom")
    protein(ax, 9, 32, 40)
    ax.text(0, 56, "phmmer, jackhmmer,\nMMseqs2: no hit", va="bottom")
    ax.text(0, 33, "kmerseek: a hit with\na known domain?", va="top")
    # Swiss-Prot sorted by how closely each protein's organism is related to the mouse, one
    # row per taxonomic rank, with the number of proteins each rank adds. The search drawn
    # here takes out the order; the other four stop at another rank.
    counts = json.loads(CLADE_COUNTS.read_text())
    c, total = counts["counts"]["mouse"], counts["entries"]
    ranks = ["species", "genus", "family", "order", "class"]
    names = ["Mus musculus", "Mus", "Muridae", "Rodentia", "Mammalia"]
    added = [c["species"]] + [c[b] - c[a] for a, b in zip(ranks, ranks[1:])]
    rows = [
        (f"{r}: {n}", f"{'' if i == 0 else '+'}{k:,}")
        for i, (r, n, k) in enumerate(zip(ranks, names, added))
    ]
    rows.append(("all other organisms", f"{total - c['class']:,}"))
    row_h, top, removed_through = 9.5, 64, 4
    ax.add_patch(
        Rectangle(
            (41, top - len(rows) * row_h),
            58.5,
            len(rows) * row_h,
            facecolor="none",
            edgecolor=BACKBONE,
            lw=0.7,
        )
    )
    icons = {4: "human", 5: "fly"}
    for i, (text, n) in enumerate(rows):
        y = top - (i + 0.5) * row_h
        if i:
            ax.plot([41, 99.5], [y + row_h / 2] * 2, color=BACKBONE, lw=0.3)
        ax.text(42.5, y, text, va="center")
        ax.text(83, y, n, va="center", ha="right")
        taken_out = i < removed_through
        if taken_out:
            ax.plot([85, 93], [y, y], color=KNOWN, lw=0.9, ls=DOTTED)
        else:
            protein(ax, 85, 93, y)
        label_box(ax, 87, 91, y, "removed" if taken_out else "known", h=5)
        if i in icons:
            icon(ax, icons[i], 94, y - 3.5, 5, 7)
    arrow(ax, (34, 38), (40.5, top - 4.5 * row_h), rad=0.15)
    ax.text(41, 66, "Swiss-Prot proteins, closest relatives first", va="bottom")
    ax.text(
        0,
        0,
        "Five searches: take out the\nmouse's species, then its\ngenus, family, order\n"
        "(drawn here) or class",
        va="bottom",
    )


def pfam_added_later(ax):
    blank(
        ax,
        "Domains Pfam added later",
        "Would a search run in 2020 have found the domain\n" "that Pfam gave this protein by 2026?",
        [key("known"), key("placed"), key("true")],
    )
    # Time runs left to right along the top; everything under a tick is that year's state.
    arrow(ax, (1, 58), (99.5, 58), color="black", lw=0.8)
    for x, label in [(24, "t0 = 2020 (Pfam 33.1)"), (77, "t1 = 2026 (Pfam 38.2)")]:
        ax.plot([x, x], [56, 60], color="black", lw=0.8)
        ax.text(x, 61, label, ha="center", va="bottom", fontweight="bold")
    ax.plot([51, 51], [2, 55], color=BACKBONE, lw=0.5, ls=(0, (2, 2)))
    # t0: a database protein has the domain; the query has none; the search is run.
    ax.text(2, 50, "database protein, domain known", va="bottom")
    protein(ax, 2, 46, 45)
    label_box(ax, 14, 30, 45, "known")
    arrow(ax, (23, 40), (23, 26))
    ax.text(25, 33, "search, at t0", va="center")
    protein(ax, 2, 46, 20)
    label_box(ax, 16, 32, 20, "placed")
    ax.text(2, 14, "query: Pfam has no domain\nfor it yet", va="top")
    # t1: the same query, which Pfam has now given a domain.
    arrow(ax, (47, 20), (55, 20), color=BACKBONE, lw=0.6)
    protein(ax, 56, 99, 20)
    label_box(ax, 69, 85, 20, "true")
    ax.text(56, 14, "the same query: Pfam has\nsince given it a domain", va="top")
    ax.text(
        77,
        40,
        "right if the box placed at t0\nand the domain known at t1\nare the same family and overlap",
        ha="center",
        va="center",
    )


def speed(ax):
    blank(ax, "Speed", "How long does the same search take in each tool?", [])
    plot = ax.inset_axes([0.40, 0.26, 0.52, 0.46])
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
    "pfam_domains_across_species": pfam_across_species,
    "scope40_ranking": scope_ranking,
    "short_linear_motifs_elm": short_motifs,
    "disordered_regions_disprot": disordered_regions,
    "proteins_other_tools_find_nothing_for": dark_proteins,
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
        draw(fig.add_axes([0.03, 0.03, 0.94, 0.94]))
        pf.save(fig, f"figures/benchmark_tests_{name}")
        plt.close(fig)
    n_rows = (len(DRAWINGS) + 1) // 2
    fig = plt.figure(figsize=((2 * w + 5) * pf.MM, n_rows * h * pf.MM))
    for i, draw in enumerate(DRAWINGS.values()):
        row, col = divmod(i, 2)
        bottom = 1 - (row + 1) / n_rows + 0.008
        draw(fig.add_axes([0.015 + col * 0.50, bottom, 0.47, 1 / n_rows - 0.02]))
    pf.save(fig, "figures/benchmark_tests_all")
    plt.close(fig)


if __name__ == "__main__":
    main()
