"""Draw what each kmerseek benchmark tests, one drawing per benchmark.

Each drawing is meant to become panel a of that benchmark's own figure, so each is saved
as its own file with its own key and no panel letter. One more file shows all six
together, for looking at them side by side.

Run from the repository root:
    python scripts/make_benchmark_test_drawings.py
Writes figures/benchmark_tests_<name>.{svg,png} and figures/benchmark_tests_all.{svg,png}.
"""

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
    t = np.linspace(x0, x1, 80)
    ax.plot(t, y + 2.2 * np.sin((t - x0) * 1.5), color=color, lw=lw, zorder=2)


def short_and_disordered(ax):
    handles = [
        Patch(facecolor=KNOWN, edgecolor=KNOWN, label="label known in the database"),
        Patch(facecolor="white", edgecolor=SEARCH, linewidth=1.2, label="label the search placed"),
        Patch(facecolor=TRUE, edgecolor=TRUE, label="true label, hidden from the search"),
        Line2D([], [], color=BACKBONE, lw=1, label="protein"),
    ]
    blank(
        ax,
        "Short motifs and disordered regions",
        "Does it still work when the label is a few residues long,\n"
        "or the region has no fixed shape?",
        handles,
    )
    # Top: a motif a few residues wide, shown small on a long protein.
    ax.text(0, 58, "Motif of 3 to 10 residues (ELM)", va="bottom", fontstyle="italic")
    protein(ax, 2, 42, 50)
    label_box(ax, 24, 26.5, 50, "known")
    arrow(ax, (45, 50), (55, 50))
    protein(ax, 58, 98, 50)
    label_box(ax, 73, 76.5, 50, "placed")
    protein(ax, 58, 98, 41)
    label_box(ax, 73.5, 76, 41, "true", h=5)
    ax.text(56, 41, "the answer", ha="right", va="center")
    # Bottom: a region with no fixed shape, drawn as a wavy stretch of the chain.
    ax.text(0, 29, "Disordered region (DisProt): the wavy stretch", va="bottom", fontstyle="italic")
    protein(ax, 2, 14, 21)
    wavy(ax, 14, 30, 21, KNOWN, lw=1.8)
    protein(ax, 30, 42, 21)
    arrow(ax, (45, 21), (55, 21))
    protein(ax, 58, 68, 21)
    wavy(ax, 68, 86, 21, BACKBONE)
    protein(ax, 86, 98, 21)
    ax.add_patch(Rectangle((67, 16.5), 20, 9, facecolor="none", edgecolor=SEARCH, lw=1.2, zorder=3))
    protein(ax, 58, 69, 7)
    wavy(ax, 69, 85, 7, TRUE, lw=1.8)
    protein(ax, 85, 98, 7)
    ax.text(56, 7, "the answer", ha="right", va="center")
    ax.text(22, 45, "protein with the label", ha="center", va="top")
    ax.text(98, 55, "related protein", ha="right", va="bottom")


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
    icon(ax, "human", 0, 31, 7, 18)
    ax.text(8, 46, "human protein", va="bottom")
    protein(ax, 8, 32, 40)
    ax.text(0, 56, "phmmer, jackhmmer,\nMMseqs2: no hit", va="bottom")
    ax.text(0, 33, "kmerseek: a hit with\na known domain?", va="top")
    # Swiss-Prot sorted by how closely each protein's organism is related to the query's.
    # One row per taxonomic rank, each rank's group drawn around the ranks inside it. The
    # run drawn here takes out the query's order; the other four runs stop at another rank.
    ranks = [
        ("species", "human"),
        ("genus", "Homo"),
        ("family", "great apes"),
        ("order", "primates"),
        ("class", "mammals"),
    ]
    row_h, top, removed_through = 8.5, 64, 4
    n_rows = len(ranks) + 2
    ax.add_patch(
        Rectangle(
            (45, top - n_rows * row_h),
            54.5,
            n_rows * row_h,
            facecolor="none",
            edgecolor=BACKBONE,
            lw=0.7,
        )
    )
    rows = [f"{rank}: {group}" for rank, group in ranks] + ["other vertebrates", "all other life"]
    icons = {4: "mouse", 5: "zebrafish", 6: "fly"}
    for i, text in enumerate(rows):
        y = top - (i + 0.5) * row_h
        if i:
            ax.plot([45, 99.5], [y + row_h / 2] * 2, color=BACKBONE, lw=0.3)
        ax.text(47, y, text, va="center")
        taken_out = i < removed_through
        if taken_out:
            ax.plot([77, 92], [y, y], color=KNOWN, lw=0.9, ls=DOTTED)
        else:
            protein(ax, 77, 92, y)
        label_box(ax, 81, 88, y, "removed" if taken_out else "known", h=5)
        if i in icons:
            icon(ax, icons[i], 93, y - 3, 5.5, 6)
    arrow(ax, (34, 38), (44.5, top - 5.5 * row_h), rad=0.15)
    ax.text(45, 66, "Swiss-Prot, closest relatives first", va="bottom")
    ax.text(
        0,
        0,
        "Five runs: take out the\nquery's species, then its\ngenus, family, order\n(drawn here) or class",
        va="bottom",
    )


def pfam_added_later(ax):
    blank(
        ax,
        "Domains Pfam added later",
        "Would a search with what Pfam knew in 2020 have placed\n"
        "a domain that Pfam only described by 2026?",
        [key("known"), key("placed"), key("true")],
    )
    # Time runs left to right along the bottom.
    arrow(ax, (2, 12), (99, 12), color="black", lw=0.8)
    for x, year, release in [(24, "2020", "Pfam 33.1"), (78, "2026", "Pfam 38.2")]:
        ax.plot([x, x], [10, 14], color="black", lw=0.8)
        ax.text(x, 8, f"{year}\n{release}", ha="center", va="top")
    ax.text(99, 14, "time", ha="right", va="bottom")
    ax.plot([51, 51], [16, 62], color=BACKBONE, lw=0.5, ls=(0, (2, 2)))
    # 2020: what is known, and the search.
    ax.text(4, 60, "a protein Pfam had annotated", va="bottom")
    protein(ax, 4, 44, 54)
    label_box(ax, 14, 30, 54, "known")
    arrow(ax, (24, 49), (24, 40))
    ax.text(26, 44.5, "search", va="center")
    protein(ax, 4, 44, 34)
    label_box(ax, 16, 32, 34, "placed")
    ax.text(4, 28, "query: no domain known there", va="top")
    # 2026: the same query, now with a domain.
    protein(ax, 58, 98, 34)
    label_box(ax, 71, 86, 34, "true")
    ax.text(58, 28, "same query: Pfam has since\ndescribed a domain there", va="top")
    ax.text(78, 52, "right if the two\nboxes overlap", ha="center", va="center")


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
    "short_motifs_and_disordered_regions": short_and_disordered,
    "scope40_ranking": scope_ranking,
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
    fig = plt.figure(figsize=((2 * w + 5) * pf.MM, 3 * h * pf.MM))
    for i, draw in enumerate(DRAWINGS.values()):
        row, col = divmod(i, 2)
        draw(fig.add_axes([0.015 + col * 0.50, 0.675 - row * 0.333, 0.47, 0.31]))
    pf.save(fig, "figures/benchmark_tests_all")
    plt.close(fig)


if __name__ == "__main__":
    main()
