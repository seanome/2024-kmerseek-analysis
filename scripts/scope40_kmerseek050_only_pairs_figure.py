"""SCOPe40, kmerseek 0.5.0: true pairs only kmerseek finds, real queries next to chance.

One row per kmerseek 0.5.0 search (an alphabet, a k-mer size k and a mismatch penalty),
grouped by the number of letters in the alphabet. x is the number of true pairs the search
finds that none of seven other tools finds (see scripts/scope40_kmerseek050_only_pairs.py),
at family, superfamily and fold level. Three marks per row, one per query set:
  filled circle   the real queries
  open circle     the same queries shuffled (chance)
  open triangle   the same queries written backwards (chance)
A search with no row for a query set in the table gets no mark for it (the count is
missing, not zero); those searches are named on stderr. With no control rows at all the
figure shows the real queries only.

Input
  tables/scope40_kmerseek050_only_pairs.tsv   setting, alphabet, queries, level,
                                              pairs_no_other_tool_finds (and others)
Output
  figures/scope40_kmerseek050_only_pairs.{svg,png}

Run: python scripts/scope40_kmerseek050_only_pairs_figure.py [--table t.tsv] [--out stem]
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_kmerseek050_only_pairs.tsv"
FIGURE = REPO / "figures" / "scope40_kmerseek050_only_pairs"
LEVELS = ["family", "superfamily", "fold"]
COUNT = "pairs_no_other_tool_finds"
# One colour per alphabet size group, the same four as scripts/scope40_roc_curves.py.
GROUP_COLOURS = ["orange", "bluish_green", "blue", "reddish_purple"]
# Query set -> (legend label, marker, filled).
QUERY_SETS = {
    "real": ("Real queries", "o", True),
    "shuffled": ("Shuffled queries (chance)", "o", False),
    "reversed": ("Reversed queries (chance)", "^", False),
}
# The settings of the SCOPe40 alphabet and k-mer size runs, in the words of
# nextflow-runs/scope40-alphabet-ksize-v040/main.nf. C is the penalty for a mismatch when a
# run of shared k-mers is extended into a region.
SETTING_WORDS = {
    "exact": "none: shared k-mers only",
    "c_min": "lowest tried",
    "c_min_x1.1": "1.1 x lowest tried",
    "c_opt": "log-odds, equal letter shares",
    "c_max": "log-odds, largest of its letters",
    "c2": "2 (kmerseek's default)",
}
MARK_PT = {"real": 3.0, "shuffled": 4.6, "reversed": 5.0}  # marker sizes
ROW_MM = 2.9  # one row of 6 pt text, with room
MIN_ROW_MM = 2.3  # 6.5 pt: below this, lines of 6 pt text touch
FRAME_MM = 24  # legend, column heads and x axis


def read_table(path):
    t = pl.read_csv(path, separator="\t")
    need = {"setting", "alphabet", "queries", "level", COUNT}
    assert need <= set(t.columns), f"{path} lacks columns {sorted(need - set(t.columns))}"
    t = t.filter(pl.col(COUNT).is_not_null())
    odd = set(t["queries"].unique()) - set(QUERY_SETS)
    assert not odd, f"{path}: unknown query set(s) {sorted(odd)}"
    assert set(t["level"].unique()) <= set(LEVELS), t["level"].unique().to_list()
    assert t.select("setting", "queries", "level").is_unique().all(), f"{path}: a search is listed twice"
    return t


def search_rows(t):
    """One entry per search, in drawing order: (group, alphabet, k, setting name, setting key)."""
    rows = []
    for setting, alphabet in t.select("setting", "alphabet").unique().iter_rows():
        name, k, penalty = setting.split(".", 2)  # the penalty name may hold a dot: c_min_x1.1
        assert name == alphabet and k[0] == "k" and k[1:].isdigit(), setting
        rows.append((alphabet_size_group(alphabet), alphabet, int(k[1:]), penalty, setting))
    return sorted(rows)


def group_heading(group, alphabets):
    lo, hi = ALPHABET_SIZE_GROUPS[group]
    size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
    if all(a.startswith("hp_") for a in alphabets):
        return f"Alphabets with {size}: the hydrophobic-polar alphabets (hp_)"
    return f"Alphabets with {size}"


def draw(t):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    pf.use_style()
    rows = search_rows(t)
    present = [q for q in QUERY_SETS if q in set(t["queries"].unique())]
    assert "real" in present, "the table has no real-query rows"
    for q in present:
        have = set(t.filter(pl.col("queries") == q)["setting"].unique())
        lacking = [r[4] for r in rows if r[4] not in have]
        if lacking:
            print(f"no {q}-query count (no mark drawn, not zero) for {len(lacking)} of {len(rows)} "
                  f"searches: {', '.join(lacking)}", file=sys.stderr)

    # y slots, top to bottom: a heading line, then that group's searches.
    y, slot, headings = 0, {}, []
    groups = sorted({r[0] for r in rows})
    for g in groups:
        members = [r for r in rows if r[0] == g]
        headings.append((y, group_heading(g, sorted({r[1] for r in members}))))
        y += 1
        for r in members:
            slot[r[4]] = y
            y += 1
        y += 0.4
    n_slots = y

    # Rows are packed closer when there are many, down to the height of a line of 6 pt text.
    row_mm = min(ROW_MM, (pf.MAX_HEIGHT_MM - FRAME_MM) / n_slots)
    assert row_mm >= MIN_ROW_MM, (
        f"{len(rows)} searches do not fit in {pf.MAX_HEIGHT_MM} mm at {MIN_ROW_MM} mm a row: split the figure")
    height = FRAME_MM + row_mm * n_slots
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, height, ncols=4, sharey=True, width_ratios=[1.9, 1, 1, 1])
    text_ax, panels = axs[0], axs[1:]

    # Row labels as three text columns, with one column head each.
    text_ax.set_ylim(n_slots - 0.4, -1.3)
    text_ax.set_xlim(0, 1)
    text_ax.axis("off")
    # The k and penalty columns start at 0 here and are moved to their places once the
    # widths of the drawn names are known (place_columns, below).
    def put(column, y0, words, **kw):
        column.append(text_ax.text(0, y0, words, va="center", ha="left", **kw))

    name_col, k_col, penalty_col = [], [], []
    for column, head in ((name_col, "Alphabet (letters)"), (k_col, "k"), (penalty_col, "Mismatch penalty")):
        put(column, -1, head, fontweight="bold")
    for y0, words in headings:
        text_ax.text(0, y0, words, va="center", ha="left", fontstyle="italic")
    previous = None
    for g, alphabet, k, penalty, setting in rows:
        y0 = slot[setting]
        if alphabet != previous:  # the name once per alphabet, on its first row
            put(name_col, y0, f"{alphabet} ({alphabet_size(alphabet)})")
            previous = alphabet
        put(k_col, y0, str(k))
        put(penalty_col, y0, SETTING_WORDS.get(penalty, penalty))

    colour = {g: pf.OKABE_ITO[GROUP_COLOURS[g]] for g in groups}
    group_of = {r[4]: r[0] for r in rows}
    for ax, level, letter in zip(panels, LEVELS, "abc"):
        ax.set_yticks(list(slot.values()))
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.grid(axis="y", linewidth=0.3, color="#dddddd")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        d = t.filter(pl.col("level") == level)
        for q in present:
            _, marker, filled = QUERY_SETS[q]
            for setting, n in d.filter(pl.col("queries") == q).select("setting", COUNT).iter_rows():
                c = colour[group_of[setting]]
                # Open marks are larger than the filled one and drawn over it, so a chance
                # count equal to the real count shows as a ring around the filled circle.
                ax.plot(n, slot[setting], marker=marker, linestyle="", markersize=MARK_PT[q],
                        markerfacecolor=c if filled else "none", markeredgecolor=c, markeredgewidth=0.7,
                        zorder=3 if filled else 4, clip_on=False)
        ax.margins(x=0.06)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))  # counts: whole numbers
        ax.ticklabel_format(axis="x", style="plain")
        ax.set_xlabel(f"True pairs only kmerseek\nfinds, {level} level")
        pf.panel_label(ax, letter, dx_pt=-2, dy_pt=2)

    marks = [Line2D([], [], marker=QUERY_SETS[q][1], linestyle="", markersize=MARK_PT[q], markeredgewidth=0.7,
                    markerfacecolor="black" if QUERY_SETS[q][2] else "none", markeredgecolor="black",
                    label=QUERY_SETS[q][0]) for q in present]
    patches = []
    for g in groups:
        lo, hi = ALPHABET_SIZE_GROUPS[g]
        patches.append(Patch(facecolor=colour[g], edgecolor="none",
                             label=f"Alphabet with {lo} letters" if lo == hi else f"Alphabet with {lo} to {hi} letters"))
    # Two legend lines: the query sets, then the colours. A legend fills column by column, so
    # the two lists are padded to one length with blank entries and interleaved.
    ncol = max(len(marks), len(patches))
    blank = Line2D([], [], linestyle="", label="")
    pad = lambda handles: handles + [blank] * (ncol - len(handles))  # noqa: E731
    # Said on the figure itself: without the chance counts a real-query count proves nothing.
    lacking = [q for q in QUERY_SETS if q not in present]
    warning = ("Chance level is not measured yet: the same searches with "
               + " and with ".join(f"{q} queries" for q in lacking)
               + " have not been run,\nso a count here may be no higher than chance.") if lacking else None
    fig.legend(handles=[h for pair in zip(pad(marks), pad(patches)) for h in pair], title=warning,
               title_fontproperties={"weight": "bold"},
               loc="outside upper center", ncol=ncol, columnspacing=1.5, handletextpad=0.4)

    # Place the k column just right of the widest alphabet name and the penalty column just
    # right of the widest k, measured on the drawn figure, then check that the penalty words
    # stop before panel a.
    def right_edge(column):
        return max(x.get_window_extent().x1 for x in column)

    gap = 5 / 72 * fig.dpi  # 5 pt between columns, in pixels
    fig.canvas.draw()
    for column, left_of in ((k_col, name_col), (penalty_col, k_col)):
        # inverted() is a snapshot, so take it after the draw that set the layout
        x = text_ax.transAxes.inverted().transform((right_edge(left_of) + gap, 0))[0]
        for words in column:
            words.set_x(x)
        fig.canvas.draw()
    over = right_edge(penalty_col) - panels[0].get_window_extent().x0
    assert over < 0, (f"the penalty column runs {over / fig.dpi * 25.4:.1f} mm into panel a: "
                      "shorten SETTING_WORDS or widen the label column")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--out", type=Path, default=FIGURE, help="file stem, without a suffix and without dots")
    a = ap.parse_args()
    assert "." not in a.out.name, f"{a.out.name}: the stem must have no dot (the suffix is added to it)"
    fig = draw(read_table(a.table))
    pf.save(fig, a.out)
    print(f"wrote {a.out}.svg and {a.out}.png")


if __name__ == "__main__":
    main()
