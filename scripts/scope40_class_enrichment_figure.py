"""SCOPe40: bar plot of which SCOP classes each search program's true pairs are concentrated in.

One panel per program: the 7 search tools, then kmerseek 0.5.0 with one panel per reduced
amino-acid alphabet (the alphabet's best search at superfamily level), grouped by the number
of letters in the alphabet. One bar per SCOP class. Bar length is the enrichment at
superfamily level: the class's share of the program's true pairs divided by the class's share
of all pairs that could be found. The axis is spaced by ratio, so 2 and 1/2 are the same
distance from 1.

Inputs
  tables/scope40_class_enrichment.tsv   from scripts/scope40_class_enrichment.py
  tables/scope40_class_names.tsv        class names as SCOPe 2.08 writes them

Outputs
  figures/scope40_class_enrichment.{svg,png}
"""
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_class_enrichment.tsv"
NAMES = REPO / "tables" / "scope40_class_names.tsv"
FIGURE = REPO / "figures" / "scope40_class_enrichment"
VERSION = "0.5.0"
LEVEL = "superfamily"
TOOLS = {  # file name -> display name, as in scripts/scope40_roc_curves.py
    "foldseek": "Foldseek",
    "foldseek_tm": "Foldseek-TM",
    "3di_sensitive": "3Di sensitive",
    "3di_exact": "3Di exact",
    "tea_sensitive": "TEA sensitive",
    "tea_exact": "TEA exact",
    "mmseqs2": "MMseqs2",
}
NCOLS = 8
FEW_PAIRS = 30  # a bar resting on fewer true pairs than this is drawn lighter
LINE_PT = 7.4  # height of one 6 pt title line
LIMITS = (1 / 16, 16)
TICKS = {1 / 4: "1/4", 1: "1", 4: "4"}
MINOR_TICKS = [1 / 8, 1 / 2, 2, 8]


def wrap_alphabet(alphabet, width=13):
    """Break a long alphabet name after an underscore so it fits above a narrow panel."""
    lines, line = [], ""
    for part in alphabet.replace("_", "_\x00").split("\x00"):
        if line and len(line) + len(part) > width:
            lines.append(line)
            line = ""
        line += part
    return lines + [line]


def search_lines(k, setting, width=13):
    one = f"k={k}, {setting}"
    return [one] if len(one) <= width else [f"k={k},", setting]


def panel_rows(table):
    """Rows of panels: the tools, then kmerseek alphabets by number of letters.

    Each entry is (program, title lines) or None for an empty slot; each row also carries
    {column index: heading} for the group that starts there.
    """
    programs = table.select("program", "tool", "alphabet", "k", "setting").unique(maintain_order=True)
    by_name = {r["program"]: r for r in programs.iter_rows(named=True)}
    assert all(t in by_name for t in TOOLS), "a tool is missing from the table"
    rows = [([(t, [name]) for t, name in TOOLS.items()], {0: "Seven search tools"})]

    kmerseek = sorted((r for r in by_name.values() if r["tool"] == "kmerseek"),
                      key=lambda r: (alphabet_size(r["alphabet"]), r["alphabet"]))
    current, headings = [], {}
    for group, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        members = [r for r in kmerseek if alphabet_size_group(r["alphabet"]) == group]
        if not members:
            continue
        heading = f"kmerseek {VERSION}, alphabets of {lo} to {hi} letters" if lo != hi else f"{lo} letters"
        for start in range(0, len(members), NCOLS):
            chunk = members[start:start + NCOLS]
            if current and len(current) + 1 + len(chunk) <= NCOLS:
                current.append(None)  # empty slot between two groups in one row
            elif current:
                rows.append((current, headings))
                current, headings = [], {}
            headings[len(current)] = heading
            current += [
                (r["program"], ["kmerseek", *wrap_alphabet(r["alphabet"]), *search_lines(r["k"], r["setting"])]) for r in chunk
            ]
    if current:
        rows.append((current, headings))
    return rows


def draw(table, class_names):
    from matplotlib.colors import to_rgb
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import ScaledTranslation

    pf.use_style()
    blue, vermillion = pf.OKABE_ITO["blue"], pf.OKABE_ITO["vermillion"]

    def light(colour):  # the same hue mixed with white
        return tuple(1 - 0.3 * (1 - c) for c in to_rgb(colour))

    classes = list(class_names)
    y_of = {c: i for i, c in enumerate(classes)}
    rows = panel_rows(table)
    shown = [slot[0] for row, _ in rows for slot in row if slot]
    values = table.filter(pl.col("program").is_in(shown) & (pl.col("enrichment") > 0))["enrichment"]
    low, high = LIMITS
    assert low < values.min() and values.max() < high, (values.min(), values.max())

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, min(pf.MAX_HEIGHT_MM, 45 * len(rows) + 20), nrows=len(rows), ncols=NCOLS,
                         sharex=True, sharey=True, squeeze=False)
    n_bars = n_light = n_zero = 0
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for r, (row, headings) in enumerate(rows):
        # every title in a row gets the same number of lines, plus an empty first line where the heading goes
        title_lines = 1 + max(len(slot[1]) for slot in row if slot)
        for c in range(NCOLS):
            ax = axs[r, c]
            slot = row[c] if c < len(row) else None
            if slot is None:
                ax.set_axis_off()
                continue
            program, title = slot
            data = table.filter(pl.col("program") == program)
            assert data.height == len(classes) and set(data["class"]) == set(classes), program
            for y in y_of.values():  # guide line from each class tick across the panel
                ax.axhline(y, color="#DDDDDD", lw=0.3, zorder=0)
            for d in data.iter_rows(named=True):
                y, e = y_of[d["class"]], d["enrichment"]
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
            n = data["n_found"].sum()
            title = [""] * (title_lines - len(title)) + title + [f"n = {n:,}"]
            ax.set_title("\n".join(title))
            ax.set_xscale("log")
            ax.set_xlim(low, high)
            ax.set_xticks(list(TICKS), list(TICKS.values()))
            ax.set_xticks(MINOR_TICKS, minor=True)
            ax.tick_params(axis="x", which="minor", labelbottom=False)
            ax.tick_params(axis="x", labelbottom=True)
            ax.tick_params(axis="y", left=(c == 0), labelleft=(c == 0))
            if c in headings:  # group heading and panel letter, above the panel titles
                up = title_lines * LINE_PT + 5
                dx = -18 if c == 0 else -4
                offset = ScaledTranslation(dx / 72, up / 72, fig.dpi_scale_trans)
                ax.text(0, 1, next(letters), transform=ax.transAxes + offset, fontsize=8, fontweight="bold",
                        ha="left", va="bottom").set_in_layout(False)
                offset = ScaledTranslation((dx + 9) / 72, (up + 0.5) / 72, fig.dpi_scale_trans)
                ax.text(0, 1, headings[c], transform=ax.transAxes + offset, ha="left", va="bottom").set_in_layout(False)
    axs[0, 0].set_ylim(len(classes) - 0.4, -0.6)
    axs[0, 0].set_yticks(list(y_of.values()),
                         [f"{c}  {name}" for c, name in class_names.items()])
    fig.supxlabel(
        f"Enrichment among true pairs at {LEVEL} level (ratio): the class's share of the program's true pairs divided by\n"
        "the class's share of all pairs that could be found. The step from 1 to 4 takes as much room as the step from 1 to 1/4.\n"
        f"n = true pairs the program found at {LEVEL} level, all classes together.",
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
    print(f"{len(shown)} panels, {n_bars} bars ({n_light} lighter), {n_zero} marks for a class with no true pair found")
    assert n_bars + n_zero == len(shown) * len(classes)
    return shown


def main():
    table = pl.read_csv(TABLE, separator="\t",
                        schema_overrides={"is_alphabet_best_at_superfamily": pl.Boolean, "shown_for_alphabet": pl.Boolean})
    table = table.filter((pl.col("level") == LEVEL) & ((pl.col("tool") != "kmerseek") | pl.col("shown_for_alphabet")))
    names = pl.read_csv(NAMES, separator="\t")
    class_names = dict(zip(names["class"], names["name"]))
    assert set(table["class"]) == set(class_names), "a class in the table has no name"
    shown = draw(table, class_names)
    not_best = table.filter((pl.col("tool") == "kmerseek") & ~pl.col("is_alphabet_best_at_superfamily"))["program"].unique()
    if len(not_best):
        print("shown with a search that is not the alphabet's best:", ", ".join(sorted(not_best)))
    print(f"wrote {FIGURE.relative_to(REPO)}.svg and .png with {len(shown)} programs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
