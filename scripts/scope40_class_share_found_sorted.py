"""SCOPe40: which search program finds the most true pairs in each SCOP class.

One panel per SCOP class (a to g). In each panel, one horizontal bar per program, sorted from
the program that finds the largest share of that class's pairs (top) to the smallest (bottom).
Bar length is share_found at superfamily level: the true pairs the program found in the class
divided by the pairs that could be found in the class. All panels share one x range.

Programs: the 7 search tools, and kmerseek 0.5.0 with one search per reduced amino-acid
alphabet (the alphabet's best search at superfamily level, `shown_for_alphabet` in the table).

Inputs
  tables/scope40_class_enrichment.tsv   from scripts/scope40_class_enrichment.py
  tables/scope40_class_names.tsv        class names as SCOPe 2.08 writes them

Outputs
  figures/scope40_class_share_found_sorted.{svg,png}
"""
import math
import sys
import textwrap
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_class_enrichment.tsv"
NAMES = REPO / "tables" / "scope40_class_names.tsv"
FIGURE = REPO / "figures" / "scope40_class_share_found_sorted"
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
NCOLS = 4
FEW_PAIRS = 30  # a bar resting on fewer true pairs than this is drawn lighter
ROW_PT = 5  # size of the program name and value written at each bar
TITLE_WIDTH = 36  # characters per title line
TOOL_COLOUR = pf.OKABE_ITO["black"]
GROUP_COLOURS = [pf.OKABE_ITO[key] for key in ("orange", "bluish_green", "blue", "reddish_purple")]
assert len(GROUP_COLOURS) == len(ALPHABET_SIZE_GROUPS)


def program_name(row):
    if row["tool"] != "kmerseek":
        return TOOLS[row["program"]]
    return f"kmerseek {row['alphabet']} k{row['k']}"


def program_colour(row):
    if row["tool"] != "kmerseek":
        return TOOL_COLOUR
    return GROUP_COLOURS[alphabet_size_group(row["alphabet"])]


def light(colour):
    """The same hue mixed with white."""
    from matplotlib.colors import to_rgb

    return tuple(1 - 0.35 * (1 - c) for c in to_rgb(colour))


def draw(table, class_names):
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch

    pf.use_style()
    classes = list(class_names)
    nrows = math.ceil(len(classes) / NCOLS)
    x_max = 100
    assert table["share_found"].max() * 100 < x_max

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, pf.MAX_HEIGHT_MM, nrows=nrows, ncols=NCOLS, sharex=True, squeeze=False)
    fig.get_layout_engine().set(w_pad=1.5 / 72, wspace=0)  # panels as wide as they can be: the longest name must fit
    labels = []  # (axes, text, bar length in %, bar is light)
    tops = {}
    n_light = n_zero = n_bars = 0
    title_lines = {c: textwrap.wrap(f"Class {c}: {name}", TITLE_WIDTH) for c, name in class_names.items()}
    most_lines = max(len(lines) for lines in title_lines.values())
    for ax, cls in zip(axs.flat, classes):
        data = table.filter(pl.col("class") == cls).sort(["share_found", "program"], descending=[True, False])
        assert data.height == N_PROGRAMS, (cls, data.height)
        assert data["n_possible"].n_unique() == 1, cls
        tops[cls] = data.row(0, named=True)
        for y, d in enumerate(data.iter_rows(named=True)):
            assert abs(d["share_found"] - d["n_found"] / d["n_possible"]) < 1e-6, d
            percent = 100 * d["n_found"] / d["n_possible"]
            few = d["n_found"] < FEW_PAIRS
            colour = program_colour(d)
            if d["n_found"] == 0:
                n_zero += 1
            else:
                ax.barh(y, percent, height=0.86, color=light(colour) if few else colour, zorder=2)
                n_bars += 1
            n_light += few and d["n_found"] > 0
            # the same colour as a square left of the axis, so the kind of program shows when the bar is too short to see
            square, = ax.plot(-0.022, y, marker="s", ms=2.6, mew=0, color=light(colour) if few else colour, ls="none",
                              transform=ax.get_yaxis_transform(), clip_on=False, zorder=3)
            square.set_in_layout(False)
            shown = f"{percent:.1f}" if percent >= 0.095 or d["n_found"] == 0 else f"{percent:.2f}"
            text = ax.text(percent, y, f" {program_name(d)}  {shown}%", fontsize=ROW_PT, ha="left", va="center",
                           zorder=3)
            text.set_in_layout(False)
            labels.append((ax, text, percent, few))
        lines = title_lines[cls]
        lines = lines + [f"{data['n_possible'][0]:,} pairs could be found"] + [""] * (most_lines - len(lines))
        ax.set_title("\n".join(lines), loc="left")
        ax.set_ylim(N_PROGRAMS - 0.4, -0.6)
        ax.set_yticks([])
        ax.set_xlim(0, x_max)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelbottom=True)
    for ax in axs.flat[len(classes):]:
        ax.set_axis_off()
    for ax, letter in zip(axs.flat, "abcdefg"):
        pf.panel_label(ax, letter, dx_pt=-7, dy_pt=(most_lines + 1) * 7.4 + 5)

    fig.supxlabel(
        f"True pairs found in the class at {LEVEL} level, as a share of the pairs that could be found in that class (%).\n"
        f"In each panel the {N_PROGRAMS} programs are sorted from the largest share (top) to the smallest. "
        "The name and the share are written at each bar;\n"
        "the square left of each bar repeats the bar's colour. "
        "Each kmerseek alphabet is shown with its best search at superfamily level; k is the k-mer length.",
        fontsize=6,
    )
    handles = [(Patch(color=TOOL_COLOUR), "Seven search tools")]
    for colour, (lo, hi) in zip(GROUP_COLOURS, ALPHABET_SIZE_GROUPS):
        size = f"{lo} to {hi} letters" if lo != hi else f"{lo} letters"
        handles.append((Patch(color=colour), f"kmerseek 0.5.0, alphabet of {size}"))
    if n_light:
        handles.append((tuple(Patch(color=light(c)) for c in [TOOL_COLOUR, *GROUP_COLOURS]),
                        f"Lighter bar: fewer than {FEW_PAIRS} true pairs found in this class"))
    fig.legend([h for h, _ in handles], [text for _, text in handles], loc="outside upper left", ncol=3,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=3)

    # A name that would run past the right edge of its panel is written inside its bar instead.
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    n_inside = 0
    for ax, text, percent, few in labels:
        if text.get_window_extent(renderer).x1 <= ax.get_window_extent(renderer).x1:
            continue
        assert not few, "a long bar resting on few pairs would need dark text inside it"
        text.set_text(text.get_text().strip() + " ")
        text.set_ha("right")
        text.set_color("white")
        n_inside += 1
        assert text.get_window_extent(renderer).x0 >= ax.get_window_extent(renderer).x0, text.get_text()
    pf.save(fig, FIGURE)
    print(f"{len(classes)} panels, {n_bars} bars ({n_light} lighter, {n_inside} with the name inside the bar), "
          f"{n_zero} programs with no true pair in a class")
    assert n_bars + n_zero == N_PROGRAMS * len(classes)
    return tops


def main():
    table = pl.read_csv(TABLE, separator="\t",
                        schema_overrides={"is_alphabet_best_at_superfamily": pl.Boolean, "shown_for_alphabet": pl.Boolean})
    table = table.filter((pl.col("level") == LEVEL) & ((pl.col("tool") != "kmerseek") | pl.col("shown_for_alphabet")))
    names = pl.read_csv(NAMES, separator="\t")
    class_names = dict(zip(names["class"], names["name"]))
    assert set(table["class"]) == set(class_names) and len(class_names) == N_CLASSES
    assert table["program"].n_unique() == N_PROGRAMS, table["program"].n_unique()
    assert set(TOOLS) == set(table.filter(pl.col("tool") != "kmerseek")["program"]), "the tools are not the seven expected"
    tops = draw(table, class_names)
    for cls, top in tops.items():
        best = table.filter(pl.col("class") == cls)["share_found"].max()
        assert top["share_found"] == best, cls
        print(f"class {cls}: top bar is {program_name(top)}, {top['n_found']:,} of {top['n_possible']:,} "
              f"= {100 * top['share_found']:.1f}%")
    print(f"wrote {FIGURE.relative_to(REPO)}.svg and .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
