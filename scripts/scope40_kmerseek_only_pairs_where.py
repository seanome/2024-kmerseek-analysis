"""SCOPe40: where the 2,207 true pairs that only kmerseek finds are.

A pair is a query and a target in the same family, superfamily or fold. A search "finds" it
when it ranks the target above the query's first different-fold hit. 2,207 pairs are found
by at least one of the 16 kmerseek 0.4.0 searches and by none of the seven other tools
(Foldseek, Foldseek-TM, 3Di sensitive and exact, TEA sensitive and exact, MMseqs2). The same
count with shuffled query sequences, 897 pairs, says how many come up by chance.

Three panels:
  a  the 12 query superfamilies with the most such pairs, and all the others summed
  b  how many of kmerseek's 9 reduced amino-acid alphabets find each pair
  c  what Foldseek did with these pairs: did not report them, or ranked them below its
     first different-fold hit (2 pairs have the same rank as that hit, a tie)

Inputs (the first two written by scripts/scope40_kmerseek_only_pairs_detail.py)
  tables/scope40_kmerseek_only_pairs_by_superfamily.tsv
  tables/scope40_kmerseek_only_pairs_detail.tsv
  tables/scope40_superfamily_names.tsv   SCOPe 2.08's name for each superfamily in panel a,
                                         copied from the SCOPe page in its "source" column

Output
  figures/scope40_kmerseek_only_pairs_where.{svg,png}
"""
import sys
import textwrap
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

BY_SUPERFAMILY = REPO / "tables" / "scope40_kmerseek_only_pairs_by_superfamily.tsv"
DETAIL = REPO / "tables" / "scope40_kmerseek_only_pairs_detail.tsv"
FIGURE = REPO / "figures" / "scope40_kmerseek_only_pairs_where"
LEVELS = ["family", "superfamily", "fold"]
N_TOP = 12
NAMES = REPO / "tables" / "scope40_superfamily_names.tsv"
NAME_WRAP = 28  # characters per line of a panel a superfamily name; a longer name goes onto two lines
CODE_GAP_PT = 5  # space between a panel a superfamily name and the column of SCOP codes, in points
# Pairs found only by kmerseek with shuffled queries, by number of alphabets that find the
# pair. Not in the two tables: printed by scripts/scope40_kmerseek_only_pairs_detail.py.
SHUFFLED_BY_N_ALPHABETS = {1: 839, 2: 46, 3: 9, 4: 2, 5: 1}
REAL_BY_N_ALPHABETS = {1: 1827, 2: 271, 3: 71, 4: 25, 5: 10, 6: 3}
NOT_REPORTED = {"family": (98, 230), "superfamily": (544, 1176), "fold": (397, 801)}
NUMBER_PT = 6  # the counts written inside the figure


def load():
    sf = pl.read_csv(BY_SUPERFAMILY, separator="\t")
    detail = pl.read_csv(DETAIL, separator="\t", infer_schema_length=None)
    assert sf["real_only"].sum() == 2207, sf["real_only"].sum()
    assert sf["shuffled_only"].sum() == 897, sf["shuffled_only"].sum()
    assert detail.height == 2207, detail.height
    assert sum(SHUFFLED_BY_N_ALPHABETS.values()) == 897

    real_by_n = dict(detail.group_by("n_alphabets").len().sort("n_alphabets").iter_rows())
    assert real_by_n == REAL_BY_N_ALPHABETS, real_by_n

    foldseek = {}
    for lv in LEVELS:
        d = detail.filter(pl.col("label") == lv)
        reported = d.filter(pl.col("fs_rank").is_not_null())
        above = reported.filter(pl.col("fs_rank") <= pl.col("fs_first_fp_rank")).height
        foldseek[lv] = dict(not_reported=d.height - reported.height,
                            below=reported.height - above, above=above)
        assert (foldseek[lv]["not_reported"], d.height) == NOT_REPORTED[lv], (lv, foldseek[lv], d.height)
    n_above = sum(f["above"] for f in foldseek.values())
    # A reported pair with no first different-fold rank for its query cannot be placed.
    n_no_fp = detail.filter(pl.col("fs_rank").is_not_null() & pl.col("fs_first_fp_rank").is_null()).height
    assert n_no_fp == 0, n_no_fp
    # Every pair Foldseek reported should sit below its first different-fold hit. Two do not:
    # they have the same rank as that hit (a tie), and get their own segment in panel c.
    assert n_above == 2, n_above
    n_tied = detail.filter(pl.col("fs_rank") == pl.col("fs_first_fp_rank")).height
    print(f"Foldseek ranked the pair at or above its first different-fold hit: {n_above} pairs, "
          f"{n_tied} of them at the same rank as that hit")
    # quote_char=None: SCOPe writes quotation marks inside some names; they are part of the name.
    names = dict(pl.read_csv(NAMES, separator="\t", quote_char=None).select("superfamily", "name").iter_rows())
    missing = [s for s in sf.sort("real_only", descending=True).head(N_TOP)["superfamily"] if s not in names]
    assert not missing, f"no SCOPe name in {NAMES.name} for {missing}"
    return sf, real_by_n, foldseek, n_above, names


def row_label(name):
    """The superfamily's name, broken onto a second line if it is long. Its SCOP code is drawn separately."""
    lines = textwrap.wrap(name, NAME_WRAP, break_long_words=False, break_on_hyphens=False)
    assert len(lines) <= 2, (name, lines)
    return "\n".join(lines)


def draw(sf, real_by_n, foldseek, n_above, names, shuffled_available=True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    pf.use_style()
    blue, grey, sky = pf.OKABE_ITO["blue"], pf.GREY, pf.OKABE_ITO["sky_blue"]
    above_colour = pf.OKABE_ITO["orange"]
    open_kw = dict(facecolors="none", edgecolors=blue, linewidths=0.6)
    fig, (ax_a, ax_b, ax_c) = pf.figure(pf.TWO_COLUMN_MM, 108, ncols=3,
                                        gridspec_kw=dict(width_ratios=[1.0, 0.8, 1.2]))

    # a. which superfamilies
    sf = sf.sort("real_only", descending=True)
    top, rest = sf.head(N_TOP), sf.tail(sf.height - N_TOP)
    codes = top["superfamily"].to_list()
    labels = [row_label(names[s]) for s in codes]
    labels.append("")  # the summed row has no name and code: its one label is drawn in the code column
    real = top["real_only"].to_list() + [rest["real_only"].sum()]
    shuffled = top["shuffled_only"].to_list() + [rest["shuffled_only"].sum()] if shuffled_available else []
    # Largest on top; a gap sets the summed row apart from the single superfamilies.
    y = [N_TOP - i for i in range(N_TOP)] + [-0.5]
    # Real just above the row's line and shuffled just below, so neither dot hides the other.
    dodge = 0.17
    if shuffled_available:
        ax_a.scatter(shuffled, [v - dodge for v in y], s=11, zorder=3, clip_on=False, **open_kw)
    ax_a.scatter(real, [v + dodge for v in y], s=11, c=blue, linewidths=0, zorder=4, clip_on=False)
    for x, yy in zip(real, y):
        ax_a.annotate(f"{x:,}", (x, yy + dodge), xytext=(4, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=NUMBER_PT)
    # Each row reads "<name>  <SCOP code>", right-aligned against the axis. The codes are their own
    # right-aligned column next to the tick marks; the names (the tick labels) end left of the widest code.
    # The summed last row has no code, so its label ends at the same place as the codes.
    tick_pt = plt.rcParams["ytick.major.size"] + plt.rcParams["ytick.major.pad"]
    code_texts = [ax_a.annotate(code, (0, yy), xycoords=ax_a.get_yaxis_transform(), xytext=(-tick_pt, 0),
                                textcoords="offset points", ha="right", va="center_baseline",
                                fontsize=plt.rcParams["ytick.labelsize"])
                  for code, yy in zip(codes + [f"all other superfamilies ({rest.height:,})"], y)]
    renderer = fig.canvas.get_renderer()
    code_column_pt = max(t.get_window_extent(renderer).width for t in code_texts[:N_TOP]) * 72 / fig.dpi
    ax_a.set_yticks(y, labels)
    ax_a.tick_params(axis="y", pad=plt.rcParams["ytick.major.pad"] + code_column_pt + CODE_GAP_PT)
    for tick in ax_a.get_yticklabels():
        tick.set_multialignment("right")
        tick.set_linespacing(1.05)
    ax_a.set_ylim(-1.2, N_TOP + 0.7)
    ax_a.set_xlim(0, max(real) * 1.15)
    ax_a.set_xlabel("True pairs only kmerseek finds (n)")
    ax_a.set_ylabel("SCOP superfamily of the query")
    ax_a.yaxis.grid(True, color="#e3e3e3", linewidth=0.3, zorder=0)
    ax_a.set_axisbelow(True)

    # b. how many alphabets agree
    if shuffled_available:
        ax_b.scatter(list(SHUFFLED_BY_N_ALPHABETS), list(SHUFFLED_BY_N_ALPHABETS.values()), s=14, zorder=3, **open_kw)
    ax_b.scatter(list(real_by_n), list(real_by_n.values()), s=14, c=blue, linewidths=0, zorder=4)
    for n, v in real_by_n.items():
        ax_b.annotate(f"{v:,}", (n, v), xytext=(4, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=NUMBER_PT)
    for n, v in (SHUFFLED_BY_N_ALPHABETS.items() if shuffled_available else []):
        ax_b.annotate(f"{v:,}", (n, v), xytext=(4, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=NUMBER_PT)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.5, 5000)
    ax_b.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_xticks(range(1, 7))
    ax_b.set_xlim(0.5, 7)
    ax_b.set_xlabel("kmerseek alphabets that find the pair,\nof 9 (n)")
    ax_b.set_ylabel("Pairs (n)")

    # c. where Foldseek put these pairs
    segments = [("not_reported", grey), ("below", sky)] + ([("above", above_colour)] if n_above else [])
    ypos = {lv: len(LEVELS) - 1 - i for i, lv in enumerate(LEVELS)}
    for lv in LEVELS:
        left = 0
        for key, colour in segments:
            n = foldseek[lv][key]
            ax_c.barh(ypos[lv], n, left=left, color=colour, height=0.6, linewidth=0)
            if n and key != "above":
                ax_c.text(left + n / 2, ypos[lv], f"{n:,}", ha="center", va="center", fontsize=NUMBER_PT,
                          rotation=90 if n < 180 else 0)
            elif n:  # too thin for a number inside: write it above the bar, with a line to the segment
                ax_c.annotate(f"{n:,}", (left + n / 2, ypos[lv] + 0.3), xytext=(0, 7), textcoords="offset points",
                              ha="center", va="bottom", fontsize=NUMBER_PT,
                              arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.5, shrinkA=0, shrinkB=0))
            left += n
        ax_c.annotate(f"{left:,} pairs", (left, ypos[lv]), xytext=(3, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=NUMBER_PT)
    ax_c.set_yticks(list(ypos.values()), list(ypos))
    ax_c.set_ylim(-0.6, len(LEVELS) - 0.4)
    ax_c.set_xlim(0, max(sum(foldseek[lv].values()) for lv in LEVELS) * 1.32)
    ax_c.set_xlabel("True pairs only kmerseek finds (n)")
    ax_c.set_ylabel("Closest SCOP level the pair shares")

    # Panel a's letter sits over the left edge of its row labels, wherever the layout puts them.
    fig.canvas.draw()
    labels_left = min(t.get_window_extent().x0 for t in ax_a.get_yticklabels() + code_texts)
    dx_a = (labels_left - ax_a.get_window_extent().x0) * 72 / fig.dpi - 10
    for ax, letter, dx in ((ax_a, "a", dx_a), (ax_b, "b", -24), (ax_c, "c", -42)):
        pf.panel_label(ax, letter, dx_pt=dx)

    handles = [
        Line2D([], [], marker="o", color=blue, linestyle="", markersize=4, label="Real queries"),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=blue, markeredgewidth=0.6,
               linestyle="", markersize=4, label="Shuffled queries (found by chance)"),
        Patch(facecolor=grey, label="Foldseek did not report the pair"),
        Patch(facecolor=sky, label="Foldseek reported it, below its first different-fold hit"),
    ]
    if not shuffled_available:
        handles[1] = Line2D([], [], color="none", label="0.6 shuffled queries: not available")
    if n_above:
        handles.append(Patch(facecolor=above_colour, label="Foldseek ranked it level with its first different-fold hit (tie)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    draw(*load())


if __name__ == "__main__":
    main()
