"""SCOPe40: two heatmaps that compare search programs within each SCOP class.

Rows are 30 programs: the 7 search tools, then kmerseek 0.5.0 with one search per reduced
amino-acid alphabet (the same search scripts/scope40_class_enrichment_figure.py shows),
grouped by the number of letters in the alphabet. Columns are the 7 SCOP classes, a to g.
Everything is at superfamily level.

Panel a answers "which program is best at class a?": the share of the class's findable pairs
that the program finds (n_found / n_possible), in percent. Colour follows the ratio between
values, so 0.1 to 1 takes as much of the colour bar as 10 to 100; otherwise every kmerseek
square would be one colour. The best program and the best kmerseek search of each class are
marked.

Panel b is the enrichment: the class's share of the program's true pairs divided by the
class's share of all findable pairs. It says where a program's own true pairs pile up, not
which program finds most.

Inputs
  tables/scope40_class_enrichment.tsv   from scripts/scope40_class_enrichment.py
  tables/scope40_class_names.tsv        class names as SCOPe 2.08 writes them

Outputs
  figures/scope40_class_heatmap.{svg,png}
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size, alphabet_size_group  # noqa: E402
from scope40_class_enrichment_figure import FEW_PAIRS, LEVEL, NAMES, TABLE, TOOLS  # noqa: E402

FIGURE = REPO / "figures" / "scope40_class_heatmap"
SHARE_LIMITS = (0.03, 100)  # percent
SHARE_TICKS = {0.1: "0.1", 1: "1", 10: "10", 100: "100"}
ENRICHMENT_LIMITS = (1 / 16, 16)
ENRICHMENT_TICKS = {1 / 8: "1/8", 1 / 4: "1/4", 1 / 2: "1/2", 1: "1", 2: "2", 4: "4", 8: "8"}
TEXT_PT = 5  # numbers written in the squares
MARK_PT = 3.2


def program_groups(table):
    """[(group heading, [(program, row label), ...]), ...] in the order the rows are drawn."""
    programs = table.select("program", "tool", "alphabet", "k").unique(maintain_order=True)
    by_name = {r["program"]: r for r in programs.iter_rows(named=True)}
    assert all(t in by_name for t in TOOLS), "a tool is missing from the table"
    groups = [("Seven search tools", list(TOOLS.items()))]
    kmerseek = sorted((r for r in by_name.values() if r["tool"] == "kmerseek"),
                      key=lambda r: (alphabet_size(r["alphabet"]), r["alphabet"]))
    for group, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        members = [r for r in kmerseek if alphabet_size_group(r["alphabet"]) == group]
        if not members:
            continue
        letters = f"{lo} to {hi} letters" if lo != hi else f"{lo} letters"
        groups.append((f"kmerseek 0.5.0, alphabets of {letters}",
                       [(r["program"], f"kmerseek {r['alphabet']}, k={r['k']}") for r in members]))
    return groups


def share_text(percent):
    """Whole numbers from 10 up, one decimal from 1 to 10, two decimals below 1."""
    if percent >= 9.95:
        return f"{percent:.0f}"
    if percent >= 0.995:
        return f"{percent:.1f}"
    return f"{percent:.2f}"


def enrichment_text(ratio):
    """Two significant figures, zeros kept: 12, 2.0, 0.85, 0.078."""
    rounded = float(f"{ratio:.2g}")
    decimals = 0 if rounded >= 10 else 1 if rounded >= 1 else 2 if rounded >= 0.1 else 3
    return f"{rounded:.{decimals}f}"


def text_colour(rgba):
    """Black on a light square, white on a dark one."""
    r, g, b = rgba[:3]
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white"


def best_per_class(table, classes, kmerseek_only):
    """{class: program with the largest share_found}; fails on a tie."""
    data = table.filter(pl.col("tool") == "kmerseek") if kmerseek_only else table
    best = {}
    for c in classes:
        rows = data.filter(pl.col("class") == c).sort("share_found", descending=True)
        assert rows["share_found"][0] > rows["share_found"][1], f"tie for the best program in class {c}"
        best[c] = rows["program"][0]
    return best


def draw(table, class_names):
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.lines import Line2D

    pf.use_style()
    classes = list(class_names)
    groups = program_groups(table)
    labels = {p: label for _, members in groups for p, label in members}
    assert len(labels) == 30 and len(classes) == 7, (len(labels), len(classes))

    # one row per program, plus one empty row above each group for its heading
    y_of, heading_y, y = {}, {}, 0
    for heading, members in groups:
        heading_y[heading] = y
        y += 1
        for program, _ in members:
            y_of[program] = y
            y += 1
    n_rows = y

    share = np.full((n_rows, len(classes)), np.nan)
    enrichment = np.full((n_rows, len(classes)), np.nan)
    few = np.zeros((n_rows, len(classes)), dtype=bool)
    for d in table.iter_rows(named=True):
        i, j = y_of[d["program"]], classes.index(d["class"])
        assert np.isnan(share[i, j]), (d["program"], d["class"])
        assert d["n_found"] > 0, "a square with no pair found needs its own mark"
        share[i, j] = 100 * d["share_found"]
        enrichment[i, j] = d["enrichment"]
        few[i, j] = d["n_found"] < FEW_PAIRS
    filled = ~np.isnan(share)
    assert filled.sum() == 210 and (~np.isnan(enrichment)).sum() == 210
    assert SHARE_LIMITS[0] < share[filled].min() and share[filled].max() <= SHARE_LIMITS[1]
    assert ENRICHMENT_LIMITS[0] < enrichment[filled].min() and enrichment[filled].max() < ENRICHMENT_LIMITS[1]

    best_all = best_per_class(table, classes, kmerseek_only=False)
    best_kmerseek = best_per_class(table, classes, kmerseek_only=True)

    n_possible = dict(table.select("class", "n_possible").unique().iter_rows())
    headers = [
        "\n".join(textwrap.wrap(f"{c}  {class_names[c]}", 28) + [f"{n_possible[c]:,} findable pairs"]) for c in classes
    ]

    blue, vermillion = pf.OKABE_ITO["blue"], pf.OKABE_ITO["vermillion"]
    panels = [
        ("a", "Share of the class's pairs found (%)", share,
         mpl.colormaps["mako_r"], LogNorm(*SHARE_LIMITS), SHARE_TICKS, share_text,
         f"Share of the class's findable pairs that the\nprogram finds (%), {LEVEL} level.\n"
         "Each labelled step along the bar is a tenfold change."),
        ("b", "Enrichment (ratio)", enrichment,
         LinearSegmentedColormap.from_list("vermillion_white_blue", [vermillion, "white", blue]),
         LogNorm(*ENRICHMENT_LIMITS), ENRICHMENT_TICKS, enrichment_text,
         f"Enrichment (ratio), {LEVEL} level: the class's share of the\n"
         "program's true pairs divided by its share of all findable pairs.\n"
         "2 and 1/2 are equally far from 1."),
    ]

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, pf.MAX_HEIGHT_MM, ncols=2, sharey=True)
    n_squares = {}
    marked = {"all": [], "kmerseek": []}
    for ax, (letter, title, values, cmap, norm, ticks, fmt, bar_label) in zip(axs, panels):
        cmap = cmap.copy()
        cmap.set_bad("white")
        mesh = ax.pcolormesh(np.arange(len(classes) + 1) - 0.5, np.arange(n_rows + 1) - 0.5, np.ma.masked_invalid(values),
                             cmap=cmap, norm=norm, edgecolors="white", linewidth=0.4)
        n_squares[letter] = 0
        for program, i in y_of.items():
            for j, c in enumerate(classes):
                colour = text_colour(cmap(norm(values[i, j])))
                ax.text(j + 0.12, i, fmt(values[i, j]), ha="center", va="center", fontsize=TEXT_PT, color=colour,
                        fontstyle="italic" if few[i, j] else "normal")
                n_squares[letter] += 1
                if letter != "a":
                    continue
                if best_all[c] == program:
                    ax.plot(j - 0.34, i, marker=">", ms=MARK_PT, mfc="white", mec="black", mew=0.5, ls="none")
                    marked["all"].append((c, program))
                if best_kmerseek[c] == program:
                    ax.plot(j - 0.34, i, marker="o", ms=MARK_PT, mfc="white", mec="black", mew=0.5, ls="none")
                    marked["kmerseek"].append((c, program))
        for heading, i in heading_y.items():
            ax.text(-0.5, i + 0.12, heading, ha="left", va="center", fontweight="bold")
        ax.set_xlim(-0.5, len(classes) - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xticks(range(len(classes)), headers, rotation=90, ha="center", va="bottom", linespacing=1.15,
                      multialignment="left")
        ax.tick_params(axis="x", top=False, bottom=False, labeltop=True, labelbottom=False, pad=1)
        ax.tick_params(axis="y", left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left")
        bar = fig.colorbar(mesh, ax=ax, location="bottom", shrink=0.9, aspect=32, pad=0.012)
        bar.set_ticks(list(ticks), labels=list(ticks.values()))
        bar.ax.minorticks_off()
        bar.set_label(bar_label)
        bar.outline.set_linewidth(0.5)
    axs[0].set_yticks(list(y_of.values()), [labels[p] for p in y_of])

    assert n_squares == {"a": 210, "b": 210}, n_squares
    assert dict(marked["all"]) == best_all and dict(marked["kmerseek"]) == best_kmerseek

    mark = dict(ms=MARK_PT, mfc="white", mec="black", mew=0.5, ls="none")
    handles = [
        (Line2D([], [], marker=">", **mark), "Panel a: the program that finds the largest share of this class's pairs"),
        (Line2D([], [], marker="o", **mark), "Panel a: the kmerseek search that finds the largest share"),
    ]
    if few.any():
        handles.append((Line2D([], [], marker=r"$\mathit{0.08}$", ms=9, color="black", mew=0, ls="none"),
                        f"Number in italics: fewer than {FEW_PAIRS} true pairs found in this class"))
    fig.legend([h for h, _ in handles], [text for _, text in handles], loc="outside upper left", ncol=3,
               handletextpad=0.6, columnspacing=1.5)

    # panel letters level with the panel headings, which sit above the rotated class names
    fig.draw_without_rendering()
    for ax, letter in zip(axs, "ab"):
        box = ax.title.get_window_extent()
        dy = (box.y0 - ax.get_window_extent().y1) * 72 / fig.dpi
        pf.panel_label(ax, letter, dx_pt=-9, dy_pt=dy)
        ax.title.set_position((0.0, 1.0))
    pf.save(fig, FIGURE)
    print(f"{len(labels)} programs, {len(classes)} classes, {n_squares['a']} squares in each panel, "
          f"{int(few.sum())} squares with fewer than {FEW_PAIRS} true pairs")
    return best_all, best_kmerseek, labels


def main():
    table = pl.read_csv(TABLE, separator="\t",
                        schema_overrides={"is_alphabet_best_at_superfamily": pl.Boolean, "shown_for_alphabet": pl.Boolean})
    table = table.filter((pl.col("level") == LEVEL) & ((pl.col("tool") != "kmerseek") | pl.col("shown_for_alphabet")))
    names = pl.read_csv(NAMES, separator="\t")
    class_names = dict(zip(names["class"], names["name"]))
    assert set(table["class"]) == set(class_names), "a class in the table has no name"
    assert table["program"].n_unique() == 30 and table.height == 210, (table["program"].n_unique(), table.height)
    wrong = table.filter(((pl.col("share_found") - pl.col("n_found") / pl.col("n_possible")).abs() > 1e-6))
    assert wrong.height == 0, "share_found is not n_found / n_possible"

    best_all, best_kmerseek, labels = draw(table, class_names)
    value = {(r["program"], r["class"]): (r["share_found"], r["n_found"], r["n_possible"]) for r in table.iter_rows(named=True)}
    print("class\tbest program (marked with a triangle)\tbest kmerseek search (marked with a circle)")
    for c, name in class_names.items():
        cells = []
        for program in (best_all[c], best_kmerseek[c]):
            s, found, possible = value[program, c]
            cells.append(f"{labels[program]}: {100 * s:.2f}% ({found:,} of {possible:,})")
        print(f"{c}  {name}\t" + "\t".join(cells))
    print(f"wrote {FIGURE.relative_to(REPO)}.svg and .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
