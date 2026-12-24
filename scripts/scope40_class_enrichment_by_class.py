"""SCOPe40: class enrichment with one panel per SCOP class, to compare programs within a class.

The same numbers as figures/scope40_class_enrichment (scripts/scope40_class_enrichment_figure.py),
turned on its side: 7 panels, one per SCOP class a to g, and one row per search program in
the same order in every panel. Reading down one panel compares the programs within a class;
reading across a row follows one program through the classes.

Programs: the 7 search tools, then kmerseek 0.5.0 with one search per reduced amino-acid
alphabet (the row marked shown_for_alphabet in the table), grouped by the number of letters
in the alphabet. Bar length is the enrichment at superfamily level: the class's share of the
program's true pairs divided by the class's share of all pairs that could be found. The axis
is spaced by ratio, so 2 and 1/2 are the same distance from 1.

Inputs
  tables/scope40_class_enrichment.tsv   from scripts/scope40_class_enrichment.py
  tables/scope40_class_names.tsv        class names as SCOPe 2.08 writes them

Outputs
  figures/scope40_class_enrichment_by_class.{svg,png}
"""
import sys
import textwrap
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_class_enrichment.tsv"
NAMES = REPO / "tables" / "scope40_class_names.tsv"
FIGURE = REPO / "figures" / "scope40_class_enrichment_by_class"
LEVEL = "superfamily"
TOOLS = {  # file name -> display name, as in scripts/scope40_class_enrichment_figure.py
    "foldseek": "Foldseek",
    "foldseek_tm": "Foldseek-TM",
    "3di_sensitive": "3Di sensitive",
    "3di_exact": "3Di exact",
    "tea_sensitive": "TEA sensitive",
    "tea_exact": "TEA exact",
    "mmseqs2": "MMseqs2",
}
N_PROGRAMS = 30
N_CLASSES = 7
FEW_PAIRS = 30  # a bar resting on fewer true pairs than this is drawn lighter
LIMITS = (1 / 16, 16)
TICKS = {1 / 4: "1/4", 1: "1", 4: "4"}
MINOR_TICKS = [1 / 8, 1 / 2, 2, 8]
GROUP_GAP = 1.6  # rows left empty between two groups of programs; the heading sits in it
TITLE_WIDTH = 15  # characters per line of a panel title


def program_rows(table):
    """The programs in the one order every panel uses.

    Returns [(heading, [(program, label), ...]), ...]: the tools first, then kmerseek
    alphabets by number of letters, and within a group by number of letters, then name.
    """
    programs = table.select("program", "tool", "alphabet", "k", "setting").unique(maintain_order=True)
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
                       [(r["program"], f"{r['alphabet']}, k={r['k']}, {r['setting']}") for r in members]))
    return groups


def draw(table, class_names):
    from matplotlib.colors import to_rgb
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    pf.use_style()
    blue, vermillion = pf.OKABE_ITO["blue"], pf.OKABE_ITO["vermillion"]

    def light(colour):  # the same hue mixed with white
        return tuple(1 - 0.3 * (1 - c) for c in to_rgb(colour))

    classes = list(class_names)
    assert len(classes) == N_CLASSES, classes
    groups = program_rows(table)
    y_of, heading_y, y = {}, {}, 0.0
    for heading, members in groups:
        heading_y[heading] = y
        y += 1
        for program, _ in members:
            y_of[program] = y
            y += 1
        y += GROUP_GAP - 1
    labels = {program: label for _, members in groups for program, label in members}
    assert len(y_of) == N_PROGRAMS, len(y_of)
    assert set(y_of) == set(table["program"]), "the rows and the table's programs differ"
    values = table.filter(pl.col("enrichment") > 0)["enrichment"]
    low, high = LIMITS
    assert low < values.min() and values.max() < high, (values.min(), values.max())

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 150, ncols=N_CLASSES, sharex=True, sharey=True)
    titles = {c: textwrap.wrap(class_names[c], TITLE_WIDTH) for c in classes}
    title_lines = max(len(t) for t in titles.values())
    n_bars = n_light = n_zero = 0
    for ax, c in zip(axs, classes):
        data = table.filter(pl.col("class") == c)
        assert data.height == N_PROGRAMS and set(data["program"]) == set(y_of), c
        assert data["n_possible"].n_unique() == 1, c
        for y in y_of.values():  # guide line from each program's tick across the panel
            ax.axhline(y, color="#DDDDDD", lw=0.3, zorder=0)
        for d in data.iter_rows(named=True):
            y, e = y_of[d["program"]], d["enrichment"]
            if d["n_found"] == 0:
                ax.plot(low * 1.25, y, marker="x", color=pf.GREY, ms=3, mew=0.8, ls="none", clip_on=False, zorder=3)
                n_zero += 1
                continue
            colour = blue if e > 1 else vermillion
            if d["n_found"] < FEW_PAIRS:
                colour = light(colour)
                n_light += 1
            ax.barh(y, e - 1, left=1, height=0.72, color=colour, zorder=2)
            n_bars += 1
        ax.axvline(1, color="black", lw=0.5, zorder=3)
        title = [""] * (title_lines - len(titles[c])) + [f"Class {c}", *titles[c], f"n = {data['n_possible'][0]:,}"]
        ax.set_title("\n".join(title))
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ax.set_xticks(list(TICKS), list(TICKS.values()))
        ax.set_xticks(MINOR_TICKS, minor=True)
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.tick_params(axis="y", left=(ax is axs[0]), labelleft=(ax is axs[0]))
    axs[0].set_ylim(max(y_of.values()) + 0.6, min(heading_y.values()) - 0.5)
    axs[0].set_yticks(list(y_of.values()), [labels[p] for p in y_of])
    for heading, y in heading_y.items():  # group heading in the gap above its rows, in line with the row labels
        axs[0].annotate(heading, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-5, 0),
                        textcoords="offset points", ha="right", va="center", fontweight="bold")
    fig.supxlabel(
        f"Enrichment among true pairs at {LEVEL} level (ratio): the class's share of the program's true pairs divided by\n"
        "the class's share of all pairs that could be found. The step from 1 to 4 takes as much room as the step from 1 to 1/4.\n"
        f"n = pairs in the class that could be found at {LEVEL} level. Each kmerseek row is one search: alphabet, k-mer size k, setting.",
        fontsize=6,
    )

    handles = [
        (Patch(color=blue), "Above 1: the class has more of the program's true pairs than its share of all pairs"),
        (Patch(color=vermillion), "Below 1: the class has fewer"),
        (Line2D([], [], color="black", lw=0.5), "1 = as many as the class's share of all pairs"),
    ]
    if n_light:
        handles.append(((Patch(color=light(blue)), Patch(color=light(vermillion))),
                        f"Lighter bar: fewer than {FEW_PAIRS} true pairs found in this class"))
    if n_zero:
        handles.append((Line2D([], [], marker="x", color=pf.GREY, ms=3, mew=0.8, ls="none"),
                        "No true pair found in this class"))
    fig.legend([h for h, _ in handles], [text for _, text in handles], loc="outside upper left", ncol=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    pf.save(fig, FIGURE)
    print(f"{N_CLASSES} panels x {len(y_of)} programs, {n_bars} bars ({n_light} lighter), "
          f"{n_zero} marks for a class with no true pair found")
    assert n_bars + n_zero == N_PROGRAMS * N_CLASSES
    return list(y_of)


def main():
    table = pl.read_csv(TABLE, separator="\t",
                        schema_overrides={"is_alphabet_best_at_superfamily": pl.Boolean, "shown_for_alphabet": pl.Boolean})
    table = table.filter((pl.col("level") == LEVEL) & ((pl.col("tool") != "kmerseek") | pl.col("shown_for_alphabet")))
    names = pl.read_csv(NAMES, separator="\t")
    class_names = dict(zip(names["class"], names["name"]))
    assert set(table["class"]) == set(class_names), "a class in the table has no name"
    assert table["program"].n_unique() == N_PROGRAMS, table["program"].n_unique()
    shown = draw(table, class_names)
    print(f"wrote {FIGURE.relative_to(REPO)}.svg and .png with {len(shown)} programs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
