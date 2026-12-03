"""Draw what each kmerseek benchmark tests, one drawing per benchmark.

Each drawing is meant to become panel a of that benchmark's own figure, so each is saved
as its own file with no panel letter. One more file shows them all together.

Design rules these drawings follow:
- The title is the question the test asks. The data set's name is the smaller line under it.
- The comparison that is scored is the largest thing in the drawing. The prediction and
  the known answer are two tracks of the same protein, one directly above the other.
- One colour, one meaning. Blue: a label the search can see in the database. Orange: what
  the search matched or predicted. Green: the known answer, hidden during the search.
  Grey band: residues the prediction and the answer share. Grey arrows: the order of steps.
- Every mark is labelled where it sits.
- Six drawings are made-up examples and say so. Only the speed drawing shows measurements.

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
NOTE = "#555555"
FLOW = "#888888"
OVERLAP = "#DCDCDC"
SMALL = 6
BOX_H = 7
PANEL_MM = (89, 62)
DOTTED = (0, (1.5, 1.5))
EXAMPLE = "Made-up example."
# Swiss-Prot proteins per taxonomic level around each benchmark species, counted from the
# flat file. The drawing reads only the level names from it.
CLADE_COUNTS = (
    Path(__file__).resolve().parents[1]
    / "data/swissprot_clade_counts/clade_counts_ten_species.json"
)

# SCOPe relations, closest first: one hue, lighter as the relation gets more distant.
SAME_FAMILY, SAME_SUPERFAMILY, SAME_FOLD = "#08519C", "#6BAED6", "#C6DBEF"
FOLD_EDGE = dict(markeredgecolor="#6BAED6", markeredgewidth=0.4)

# Search times, kmerseek PR 162: 1,000 queries against Swiss-Prot (575,748 proteins).
# kmerseek is one measured value; the other two are the ranges over repeated runs.
SEARCH_SECONDS = {"kmerseek": (9.7, 9.7), "MMseqs2": (15, 20), "DIAMOND": (65, 80)}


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


def header(ax, question, source):
    """Empty panel, 100 by 100 units: the question on top, the data set under it."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(0, 100, question, fontweight="bold", va="top")
    ax.text(0, 93.5, source, va="top", fontsize=SMALL, color=NOTE)


def note(ax, x, y, text, **kw):
    kw.setdefault("fontsize", SMALL)
    kw.setdefault("color", NOTE)
    ax.text(x, y, text, **kw)


def protein(ax, x0, x1, y):
    """A protein: a thin line for the chain."""
    ax.plot([x0, x1], [y, y], color=BACKBONE, lw=1, solid_capstyle="butt", zorder=1)


def label_box(ax, x0, x1, y, kind, h=BOX_H, text=None):
    """A labelled region (domain, motif) on a protein line."""
    style = {
        "known": dict(facecolor=KNOWN, edgecolor=KNOWN),
        "true": dict(facecolor=TRUE, edgecolor=TRUE),
        "placed": dict(facecolor="white", edgecolor=SEARCH, linewidth=1.2),
    }[kind]
    ax.add_patch(Rectangle((x0, y - h / 2), x1 - x0, h, zorder=2, **style))
    if text:
        ax.text(
            (x0 + x1) / 2,
            y - 0.3,
            text,
            ha="center",
            va="center",
            fontsize=SMALL,
            color=INK if kind == "placed" else "white",
            zorder=3,
        )


def irregular(ax, x0, x1, y, color, lw=1.2):
    """A disordered stretch of chain: a loose, uneven line with no repeating shape."""
    n = max(6, int((x1 - x0) / 1.5))
    rng = np.random.default_rng(int(x0 * 7 + x1 * 3))
    ys = y + rng.uniform(-3.2, 3.2, n)
    ys[0] = ys[-1] = y
    ax.plot(np.linspace(x0, x1, n), ys, color=color, lw=lw, solid_joinstyle="round", zorder=2)


def kmers(ax, starts, y, width=3.2):
    """Short k-mers found on a protein, drawn as dashes just under its line."""
    for x in starts:
        ax.add_patch(Rectangle((x, y - 1), width, 1.8, color=SEARCH, zorder=3))


def step(ax, start, end):
    """A grey arrow: this step comes before that one. Carries no biology."""
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=5, color=FLOW, lw=0.8, zorder=4
        )
    )


def shared(ax, x0, x1, y_top, y_bottom):
    """Grey band over the residues the prediction and the known answer share."""
    ax.add_patch(
        Rectangle(
            (x0, y_bottom), x1 - x0, y_top - y_bottom, facecolor=OVERLAP, edgecolor="none", zorder=0
        )
    )


# ---------------------------------------------------------------- one drawing per benchmark


def pfam_across_species(ax):
    header(
        ax, "Is the domain placed on the right residues?", f"Pfam domains across species. {EXAMPLE}"
    )
    # Database side. The two species' proteins sit side by side: nothing is aligned.
    icon(ax, "mouse", 0, 61, 8, 14)
    ax.text(4, 60, "mouse", ha="center", va="top")
    protein(ax, 10, 38, 68)
    label_box(ax, 17, 31, 68, "known", text="kinase")
    ax.text(24, 73, "known domain", ha="center", va="bottom")
    kmers(ax, [18.5, 22.5, 26.5], 62)
    step(ax, (39, 68), (45, 68))
    note(ax, 41, 60, "shared\nk-mers", ha="center", va="top")
    # Query side: two views of one human protein on the same coordinates.
    icon(ax, "human", 47.5, 53, 6, 18)
    note(ax, 99, 81, "one human protein, drawn twice", ha="right", va="bottom")
    protein(ax, 55, 99, 68)
    label_box(ax, 70, 88, 68, "placed", text="kinase")
    ax.text(79, 73, "predicted domain", ha="center", va="bottom")
    protein(ax, 55, 99, 56)
    label_box(ax, 73, 91, 56, "true", text="kinase")
    shared(ax, 73, 88, 64.5, 59.5)
    ax.text(77, 51, "known domain, hidden during search", ha="center", va="top")
    # The rule, with one example that counts and one that does not.
    ax.text(
        0,
        36,
        "A prediction counts when it is\nthe same family, and\nshared residues ÷\n"
        "residues covered by either\nis 0.5 or more.",
        va="top",
    )
    for x0, pred, true, label, verdict in [
        (46, (0, 17), (3, 20), "70 ÷ 100 = 0.7", "counts"),
        (73, (0, 12), (6, 26), "30 ÷ 130 = 0.2", "does not count"),
    ]:
        label_box(ax, x0 + pred[0], x0 + pred[1], 32, "placed", h=4)
        label_box(ax, x0 + true[0], x0 + true[1], 24, "true", h=4)
        shared(ax, x0 + true[0], x0 + pred[1], 30, 26)
        mid = x0 + max(pred[1], true[1]) / 2
        note(ax, mid, 19, label, ha="center", va="top", color=INK)
        note(ax, mid, 13, verdict, ha="center", va="top", color=INK, fontweight="bold")


def short_motifs(ax):
    header(ax, "Does the match cover the motif?", f"Short motifs from ELM. {EXAMPLE}")
    # Context, small: whole proteins are searched; no motif is labelled in the database.
    icon(ax, "mouse", 0, 69, 8, 14)
    protein(ax, 10, 36, 76)
    note(ax, 23, 79.5, "whole mouse protein", ha="center", va="bottom")
    kmers(ax, [17, 21.5, 26], 72.5)
    step(ax, (38, 76), (45, 76))
    icon(ax, "human", 46, 67, 6, 18)
    protein(ax, 55, 99, 76)
    label_box(ax, 70, 86, 76, "placed", h=6)
    label_box(ax, 79, 82, 76, "true", h=3)
    note(ax, 62, 79.5, "whole human protein", ha="center", va="bottom")
    # The same stretch enlarged, one square per residue of the motif.
    for x_small, x_big in [(70, 18), (86, 99)]:
        ax.plot([x_small, x_big], [73, 55], color=FLOW, lw=0.4)
    ax.add_patch(Rectangle((18, 14), 81, 41, facecolor="none", edgecolor=FLOW, lw=0.5))
    note(ax, 19.5, 53.5, "Enlarged region", va="top")
    pitch, left = 4, 24
    protein(ax, 21, 97, 41)
    label_box(ax, left, left + 14 * pitch, 41, "placed", h=6)
    ax.text(left + 7 * pitch, 45.5, "matched region", ha="center", va="bottom")
    protein(ax, 21, 97, 29)
    for i in range(6, 16):
        ax.add_patch(
            Rectangle((left + i * pitch + 0.35, 26), pitch - 0.7, 6, facecolor=TRUE, zorder=2)
        )
    shared(ax, left + 6 * pitch, left + 14 * pitch, 38, 32)
    ax.text(
        left + 11 * pitch,
        24,
        "known motif, 10 residues, hidden during search",
        ha="center",
        va="top",
    )
    ax.text(99, 9, "8 of 10 motif residues covered = 80%: counts", ha="right", va="center")
    note(
        ax,
        99,
        3,
        "Counts at 80% or more. The match may run past the motif.",
        ha="right",
        va="center",
    )


def disordered_regions(ax):
    header(ax, "Does the search still work on disordered proteins?", f"DisProt. {EXAMPLE}")
    note(ax, 0, 81, "human query proteins", va="bottom")
    note(ax, 44, 81, "search whole\nproteins", ha="center", va="bottom")
    note(ax, 56, 81, "hits, best first; one score per group", va="bottom")
    groups = [
        (66, "ordered (disorder score under 0.2)", (8, 24), None, "GXGGXX"),
        (47, "partly disordered (0.2 to 0.5)", (5, 17), (21, 32), "GGXGXX"),
        (28, "disordered (over 0.5)", (4, 10), (13, 35), "GXGXGX"),
    ]
    for y, name, domain, loose, hits in groups:
        ax.text(0, y + 5.5, name, va="bottom")
        protein(ax, 2, 36, y)
        label_box(ax, *domain, y, "true", h=6, text="Pfam domain" if not loose else None)
        if loose:
            ax.plot(loose, [y, y], color="white", lw=2, zorder=1.5)
            irregular(ax, *loose, y, BACKBONE)
        step(ax, (38, y), (50, y))
        for x, hit in zip(np.arange(58, 99, 7), hits):
            if hit == "G":
                ax.plot([x], [y], "o", ms=5, color=TRUE)
            else:
                ax.plot([x], [y], "x", ms=5, color="black")
        note(ax, 24, 23, "disordered segment", ha="center", va="top")
    ax.plot([2], [10], "o", ms=5, color=TRUE)
    ax.text(5, 10, "hit shares a Pfam family with the query: right", va="center")
    ax.plot([2], [3.5], "x", ms=5, color="black")
    ax.text(5, 3.5, "it does not: wrong", va="center")
    note(ax, 99, 3.5, "Where on the protein it matched is not checked.", ha="right", va="center")


def scope_ranking(ax):
    header(ax, "How many family members rank above the first wrong fold?", f"SCOPe40. {EXAMPLE}")
    dot = dict(marker="o", ls="none", ms=4.5)
    # Small inset: SCOPe's groups, one inside the next.
    for (x0, y0, w, h), name in [
        ((0, 28, 28, 54), "fold"),
        ((2, 31, 21.5, 41), "superfamily"),
        ((4, 34, 14, 27), "family"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=1.5",
                facecolor="none",
                edgecolor=BACKBONE,
                lw=0.6,
            )
        )
        note(ax, x0 + 1.2, y0 + h - 1.5, name, va="top", color=INK)
    ax.plot([7.5], [48], marker="*", ms=6.5, color="black", ls="none")
    ax.plot([13.5, 8, 14, 11], [50, 39, 40, 44.5], color=SAME_FAMILY, **dot)
    ax.plot([20.5, 21], [52, 38], color=SAME_SUPERFAMILY, **dot)
    ax.plot([25.7, 26], [62, 40], color=SAME_FOLD, **dot, **FOLD_EDGE)
    ax.plot([31.5], [55], marker="x", ms=4.5, color="black", ls="none")
    # Main event: the ranked hit list, counted up to the first hit from another fold.
    ax.text(37, 80, "hits for the query, best first", va="bottom")
    xs = np.arange(40, 92, 8.5)
    kinds = [SAME_FAMILY, SAME_FAMILY, SAME_SUPERFAMILY, SAME_FAMILY, None, SAME_FOLD, SAME_FAMILY]
    adds = ["+1", "+1", "+0", "+1"]
    stop = xs[4]
    for rank, (x, c) in enumerate(zip(xs, kinds), start=1):
        after = x > stop
        note(ax, x, 73, str(rank), ha="center", va="bottom", color=NOTE if after else INK)
        fade = dict(alpha=0.5) if after else {}
        if c is None:
            ax.plot([x], [66], marker="x", ms=6, mew=1.4, color="black", ls="none")
        else:
            edge = FOLD_EDGE if c == SAME_FOLD else {}
            ax.plot([x], [66], color=c, marker="o", ls="none", ms=6, **edge, **fade)
    for x, add in zip(xs, adds):
        ax.text(x, 57, add, ha="center", va="center", fontweight="bold" if add == "+1" else None)
    ax.plot([stop, stop], [44, 71.5], color="black", lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.text(stop, 42, "stop: first hit from\nanother fold", ha="center", va="top")
    note(ax, (xs[5] + xs[6]) / 2, 57, "after the stop:\nnot counted", ha="center", va="center")
    note(ax, 37, 49, "+1: a family member", va="center")
    ax.text(37, 23, "3 of 4 family members = 75%", va="center", fontweight="bold")
    note(ax, 37, 17.5, "The query itself is left out.", va="center")
    # Key: each hit is in exactly one of these groups.
    key = [
        (0, 8, "*", "black", "query"),
        (14, 8, "o", SAME_FAMILY, "same family"),
        (38, 8, "o", SAME_SUPERFAMILY, "same superfamily, other family"),
        (0, 2, "o", SAME_FOLD, "same fold, other superfamily"),
        (38, 2, "x", "black", "another fold"),
    ]
    for x, y, marker, c, name in key:
        edge = FOLD_EDGE if c == SAME_FOLD else {}
        ax.plot([x + 1.5], [y], marker=marker, ms=4.5, color=c, ls="none", **edge)
        note(ax, x + 4, y, name, va="center", color=INK)


def clade_ablation(ax):
    header(
        ax,
        "How distant can the nearest relative be?",
        "Swiss-Prot with relatives removed. Planned, not yet run.",
    )
    ranks = json.loads(CLADE_COUNTS.read_text())["ranks"]
    note(
        ax,
        0,
        84,
        "remove relatives  →  find proteins the other tools miss  →  test kmerseek on them",
        va="center",
    )
    # Key first, then the grid: one column per search, one row per group of organisms.
    ax.add_patch(Rectangle((0, 72.5), 4, 6, facecolor=KNOWN, edgecolor=KNOWN, lw=0.9))
    ax.text(5.5, 75.5, "kept", va="center")
    ax.add_patch(Rectangle((16, 72.5), 4, 6, facecolor="white", edgecolor=KNOWN, lw=0.9, ls=DOTTED))
    ax.text(21.5, 75.5, "removed", va="center")
    xs = [49.5 + 11 * j for j in range(5)]
    ax.text(xs[2], 75.5, "group removed from the database", ha="center", va="center")
    for x, rank in zip(xs, ranks):
        ax.text(x, 67.5, rank, ha="center", va="center")
    ax.plot([xs[0] - 5, xs[-1] + 5], [71.5, 71.5], color=BACKBONE, lw=0.5)
    rows = [
        "Mus musculus",
        "other Mus",
        "other Muridae",
        "other Rodentia",
        "other Mammalia",
        "all other organisms",
    ]
    icon(ax, "mouse", 0, 31, 9, 15)
    ax.text(4.5, 30, "query:\nmouse", ha="center", va="top")
    for i, name in enumerate(rows):
        y = 58 - 9.5 * i
        ax.text(13, y, name, va="center", fontstyle="italic" if i < 2 else "normal")
        for j, x in enumerate(xs):
            if i <= j:
                style = dict(facecolor="white", edgecolor=KNOWN, lw=0.9, ls=DOTTED)
            else:
                style = dict(facecolor=KNOWN, edgecolor=KNOWN, lw=0.9)
            ax.add_patch(Rectangle((x - 2.5, y - 3), 5, 6, **style))
    note(ax, 99, 2, "five searches, one per column", ha="right", va="center")


def pfam_added_later(ax):
    header(
        ax,
        "Would a 2020 search find a domain Pfam added later?",
        f"Domains Pfam added later. {EXAMPLE}",
    )
    # Time runs down the left side. Only 2020 data goes into the prediction.
    ax.add_patch(
        FancyArrowPatch((2, 84), (2, 22), arrowstyle="-|>", mutation_scale=6, color="black", lw=0.8)
    )
    for y in (62, 48):
        ax.plot([0.5, 3.5], [y, y], color="black", lw=0.8)
    ax.text(5, 83, "2020: predict\nusing Pfam 33.1", va="top", fontweight="bold")
    protein(ax, 6, 34, 62)
    label_box(ax, 12, 26, 62, "known", text="family A")
    note(ax, 19, 66.5, "database protein", ha="center", va="bottom", color=INK)
    step(ax, (36, 62), (47, 62))
    # The query protein, the same in both years.
    ax.add_patch(
        FancyBboxPatch(
            (49, 35),
            51,
            46,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor="none",
            edgecolor=FLOW,
            lw=0.5,
        )
    )
    note(ax, 50.5, 79.5, "the same query protein", va="top", color=INK)
    protein(ax, 52, 98, 62)
    label_box(ax, 72, 88, 62, "placed", text="family A")
    ax.text(80, 67, "predicted domain", ha="center", va="bottom")
    protein(ax, 52, 98, 48)
    label_box(ax, 74, 90, 48, "true", text="family A")
    shared(ax, 74, 88, 58.5, 51.5)
    ax.text(75, 43, "domain Pfam added by 2026", ha="center", va="top")
    ax.text(5, 51, "2026: evaluate\nusing Pfam 38.2", va="top", fontweight="bold")
    step(ax, (36, 48), (47, 48))
    ax.text(
        99,
        24,
        "Counts when the family is the same\nand the positions overlap.",
        ha="right",
        va="top",
    )
    note(ax, 99, 9, "In 2020 the query had no Pfam domain at all.", ha="right", va="top")


def speed(ax):
    header(
        ax,
        "How fast is the search?",
        "1,000 queries against Swiss-Prot (575,748 proteins). Measured.",
    )
    plot = ax.inset_axes([0.22, 0.26, 0.74, 0.54])
    names = list(SEARCH_SECONDS)
    for i, n in enumerate(names):
        lo, hi = SEARCH_SECONDS[n]
        if lo == hi:
            plot.plot([lo], [i], "o", color="black", ms=5)
            plot.text(hi + 4, i, f"{lo:g} s, one run", va="center", fontweight="bold")
        else:
            plot.errorbar(
                (lo + hi) / 2,
                i,
                xerr=(hi - lo) / 2,
                fmt="none",
                ecolor=pf.GREY,
                capsize=3,
                elinewidth=1.4,
                capthick=1.4,
            )
            plot.text(hi + 4, i, f"{lo:g} to {hi:g} s, range of repeated runs", va="center")
    plot.set_yticks(range(len(names)), names)
    plot.get_yticklabels()[0].set_fontweight("bold")
    plot.set_ylim(len(names) - 0.5, -0.5)
    plot.set_xlim(0, 140)
    plot.set_xticks([0, 20, 40, 60, 80])
    plot.set_xlabel("Search time (s); lower is faster", loc="left")
    note(ax, 0, 2, "kmerseek settings: hp_lehninger2 alphabet, k = 24.", va="center")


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
