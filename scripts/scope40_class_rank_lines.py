"""SCOPe40: rank of every search program within every SCOP class, to see whether the order changes.

Panel a: one column per SCOP class a to g, and in each column the 30 programs placed by
their rank within that class. The rank is by the share of the class's pairs the program
finds at superfamily level (share_found = n_found / n_possible); rank 1 finds the largest
share. Programs with the same share get the same rank. A thin line joins the same program
from column to column so the eye can follow it; classes are categories, so the line
carries no values in between.

Panel b: the share itself, for the program ranked 1 in each class and for the kmerseek
search ranked highest in that class, so that the ranks are not read as sizes.

Programs: the 7 search tools, and kmerseek 0.5.0 with one search per reduced amino-acid
alphabet (the row marked shown_for_alphabet in the table).

Inputs
  tables/scope40_class_enrichment.tsv   from scripts/scope40_class_enrichment.py
  tables/scope40_class_names.tsv        class names as SCOPe 2.08 writes them

Outputs
  figures/scope40_class_rank_lines.{svg,png}
"""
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
FIGURE = REPO / "figures" / "scope40_class_rank_lines"
LEVEL = "superfamily"
TOOLS = {  # file name -> (display name, marker); names as in scripts/scope40_class_enrichment_figure.py
    "foldseek": ("Foldseek", "o"),
    "foldseek_tm": ("Foldseek-TM", "s"),
    "3di_sensitive": ("3Di sensitive", "^"),
    "3di_exact": ("3Di exact", "v"),
    "tea_sensitive": ("TEA sensitive", "D"),
    "tea_exact": ("TEA exact", "P"),
    "mmseqs2": ("MMseqs2", "X"),
}
GROUP_COLOURS = ["orange", "bluish_green", "blue", "reddish_purple"]  # pf.OKABE_ITO keys, one per ALPHABET_SIZE_GROUPS entry
N_PROGRAMS = 30
N_CLASSES = 7
LEFT_ROOM = 1.2  # room left of the first column for the tool names, in columns
RIGHT_ROOM = 4.2  # room right of the last column for the program names
DODGE = 0.07  # programs tied at one rank sit this far apart, in columns
LABEL_PT = 6  # names written inside the panels, the size of the tick labels


def tint(colour, strength=0.45):
    """The same hue mixed with white, for the line that joins one program's marks."""
    from matplotlib.colors import to_rgb

    return tuple(1 - strength * (1 - c) for c in to_rgb(colour))


def read_table():
    table = pl.read_csv(TABLE, separator="\t",
                        schema_overrides={"is_alphabet_best_at_superfamily": pl.Boolean, "shown_for_alphabet": pl.Boolean})
    table = table.filter((pl.col("level") == LEVEL) & ((pl.col("tool") != "kmerseek") | pl.col("shown_for_alphabet")))
    assert table["program"].n_unique() == N_PROGRAMS, table["program"].n_unique()
    assert table["class"].n_unique() == N_CLASSES, table["class"].n_unique()
    assert table.height == N_PROGRAMS * N_CLASSES
    assert (table["share_found"] - table["n_found"] / table["n_possible"]).abs().max() < 1e-5
    # rank from the counts: within a class every program has the same n_possible, so equal counts are equal shares
    return table.with_columns(
        rank=pl.col("n_found").rank("min", descending=True).over("class").cast(pl.Int64),
    ).with_columns(n_tied=pl.len().over("class", "rank"))


def program_styles(table):
    """program -> dict(label, colour, marker, is_tool, group)."""
    styles = {}
    for r in table.select("program", "tool", "alphabet", "k", "setting").unique(maintain_order=True).iter_rows(named=True):
        if r["tool"] == "kmerseek":
            group = alphabet_size_group(r["alphabet"])
            styles[r["program"]] = dict(label=f"{r['alphabet']}, k={r['k']}, {r['setting']}", is_tool=False, group=group,
                                        colour=pf.OKABE_ITO[GROUP_COLOURS[group]], marker="o")
        else:
            name, marker = TOOLS[r["program"]]
            styles[r["program"]] = dict(label=name, is_tool=True, group=None, colour="black", marker=marker)
    assert sum(s["is_tool"] for s in styles.values()) == len(TOOLS)
    return styles


def draw_ranks(ax, table, class_names, styles):
    classes = list(class_names)
    x_of = {c: i for i, c in enumerate(classes)}
    # where each program sits in each column: tied programs side by side at their shared rank
    place = {}
    for (c, rank), tied in table.sort("program").group_by(["class", "rank"], maintain_order=True):
        for i, program in enumerate(tied["program"]):
            place[program, c] = (x_of[c] + (i - (tied.height - 1) / 2) * 2 * DODGE, rank)
        if tied.height > 1:  # the note goes right of the marks, or left in the last column, where the names are
            side = -1 if c == classes[-1] else 1
            ax.annotate(f"{tied.height} tied", (x_of[c] + side * (tied.height - 1) * DODGE, rank), xytext=(4 * side, 0),
                        textcoords="offset points", ha="right" if side < 0 else "left", va="center", fontsize=5, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    for x in x_of.values():  # guide line down each class column
        ax.axvline(x, color="#DDDDDD", lw=0.3, zorder=0)
    for program, s in sorted(styles.items(), key=lambda kv: kv[1]["is_tool"]):  # tools last, on top
        xs, ys = zip(*(place[program, c] for c in classes))
        ax.plot(xs, ys, color=tint(s["colour"]), lw=0.5, zorder=2 + s["is_tool"])
        ax.plot(xs, ys, ls="none", marker=s["marker"], color=s["colour"], ms=3.6 if s["is_tool"] else 2.2,
                mec="white" if s["is_tool"] else "none", mew=0.3, zorder=4 + s["is_tool"])

    # names: tools at both ends, kmerseek searches at the right end, one line per program in rank order
    first, last = classes[0], classes[-1]
    for program, s in styles.items():
        if s["is_tool"]:
            x, rank = place[program, first]
            ax.text(x - 0.15, rank, s["label"], ha="right", va="center", fontsize=LABEL_PT).set_in_layout(False)
    final = table.filter(pl.col("class") == last).sort("rank", "program")
    for slot, r in enumerate(final.iter_rows(named=True), start=1):
        s = styles[r["program"]]
        x, rank = place[r["program"], last]
        label = s["label"] if s["is_tool"] else f"kmerseek {s['label']}"
        x_text = x_of[last] + 0.42
        ax.plot([x + 0.07, x_text - 0.05], [rank, slot], color=pf.GREY, lw=0.3, zorder=1)
        ax.text(x_text, slot, label, ha="left", va="center", fontsize=LABEL_PT).set_in_layout(False)

    ax.set_xlim(-LEFT_ROOM, len(classes) - 1 + RIGHT_ROOM)
    ax.set_ylim(N_PROGRAMS + 0.7, 0.3)
    ax.set_yticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_ylabel("Rank within the class (1 = finds the largest\nshare of the class's pairs)")
    ax.xaxis.tick_top()
    ax.set_xticks(list(x_of.values()),
                  ["\n".join([f"Class {c}", *textwrap.wrap(class_names[c], 12)]) for c in classes])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    return len(place)


def draw_shares(ax, table, class_names, styles):
    """Two bars per class: the program ranked 1, and the kmerseek search ranked highest."""
    classes = list(class_names)
    summary, ticks = [], []
    for i, c in enumerate(classes):
        data = table.filter(pl.col("class") == c).sort("rank", "program")
        top = data.row(0, named=True)
        best = data.filter(pl.col("tool") == "kmerseek").row(0, named=True)
        assert styles[top["program"]]["is_tool"], "the top program is a kmerseek search: the bar colours need rethinking"
        assert top["n_tied"] == 1 and best["n_tied"] == 1, "a tie at the top needs both programs named"
        for dy, r, extra in ((-0.22, top, ""), (0.22, best, f", rank {best['rank']}")):
            s = styles[r["program"]]
            share = 100 * r["n_found"] / r["n_possible"]
            ax.barh(i + dy, share, height=0.36, color=s["colour"], zorder=2)
            name = s["label"] if s["is_tool"] else f"kmerseek {s['label']}"
            ax.text(share + 1, i + dy, f"{share:.1f}%  {name} ({r['n_found']:,} of {r['n_possible']:,}{extra})",
                    ha="left", va="center", fontsize=LABEL_PT).set_in_layout(False)
        ticks.append("\n".join(textwrap.wrap(f"Class {c}: {class_names[c]}", 34)))
        summary.append((c, styles[top["program"]]["label"], top["n_found"] / top["n_possible"],
                        styles[best["program"]]["label"], best["rank"], best["n_found"] / best["n_possible"]))
    ax.set_yticks(range(len(classes)), ticks)
    ax.set_ylim(len(classes) - 0.45, -0.55)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel(f"Share of the class's pairs found at {LEVEL} level (%)", x=50 / 135)
    return summary


def main():
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    table = read_table()
    names = pl.read_csv(NAMES, separator="\t")
    class_names = dict(zip(names["class"], names["name"]))
    assert set(table["class"]) == set(class_names) and len(class_names) == N_CLASSES
    pf.use_style()
    styles = program_styles(table)
    assert len(styles) == N_PROGRAMS

    # panel a spans the full width; panel b starts further right, so its long class names
    # sit under panel a and do not push panel a's left edge inwards
    fig, placeholder = pf.figure(pf.TWO_COLUMN_MM, 170)
    placeholder.remove()
    grid = fig.add_gridspec(2, 2, height_ratios=[2.9, 1], width_ratios=[0.03, 1])
    ax_rank, ax_share = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 1])
    n_points = draw_ranks(ax_rank, table, class_names, styles)
    assert n_points == N_PROGRAMS * N_CLASSES
    summary = draw_shares(ax_share, table, class_names, styles)
    pf.panel_label(ax_rank, "a", dx_pt=-30, dy_pt=30)
    pf.panel_label(ax_share, "b", dx_pt=-30)

    handles = [(Line2D([], [], ls="none", marker=m, color="black", ms=3.6, mec="white", mew=0.3), name)
               for name, m in TOOLS.values()]
    handles.append((Line2D([], [], color=tint("black"), lw=0.5),
                    "Line: joins the same program from class to class; it carries no values in between"))
    for (lo, hi), key in zip(ALPHABET_SIZE_GROUPS, GROUP_COLOURS):
        letters = f"{lo} to {hi}" if lo != hi else f"{lo}"
        n = sum(1 for s in styles.values() if s["group"] is not None and ALPHABET_SIZE_GROUPS[s["group"]] == (lo, hi))
        colour = pf.OKABE_ITO[key]
        handles.append((Line2D([], [], marker="o", color=tint(colour), mfc=colour, mec="none", ms=2.2, lw=0.5),
                        f"kmerseek 0.5.0, alphabet of {letters} letters ({n} search{'es' if n != 1 else ''})"))
    handles.append((Patch(color="black"), "b: the program ranked 1 in the class (always one of the 7 tools)"))
    handles.append((tuple(Patch(color=pf.OKABE_ITO[key]) for key in GROUP_COLOURS),
                    "b: the kmerseek search ranked highest in the class, in the colour of its alphabet's number of letters"))
    assert len(handles) == 2 * len(TOOLS)  # two legend columns: the tools' marks, then everything else
    fig.legend([h for h, _ in handles], [t for _, t in handles], loc="outside upper left", ncol=2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    pf.save(fig, FIGURE)

    ranks = table.pivot("class", index="program", values="rank")
    with pl.Config(tbl_rows=40, tbl_cols=10, fmt_str_lengths=45):
        print(ranks)
    for c, top, top_share, best, rank, share in summary:
        print(f"class {c}: rank 1 {top} {100 * top_share:.1f}%; best kmerseek {best}, rank {rank}, {100 * share:.1f}%")
    tied = table.filter(pl.col("n_tied") > 1).select("class", "rank", "n_tied").unique().sort("class", "rank")
    print("ties (class, rank, programs tied):", tied.rows())
    print(f"wrote {FIGURE.relative_to(REPO)}.svg and .png with {len(styles)} programs in {len(class_names)} classes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
