"""SCOPe40, P-loop queries: true pairs each search reaches at the pattern's number of wrong hits.

The PROSITE P-loop pattern PS00017, [AG].{4}GK[ST], used as a search (a domain with the
pattern "hits" every other domain with it) reports, for the 238 queries of superfamily
c.37.1 that have the pattern, 56,406 true pairs (same superfamily) and 48,314 different-fold
pairs. A pattern gives no score, so it is one point, not a curve.

For each search, the hits of all 344 c.37.1 queries are pooled and sorted by the search's
score (different-fold hits first among equal scores). This script reads how many true pairs
the search has reached
  before its first different-fold hit,
  when it has passed as many different-fold hits as the pattern reports, and
  at the end of its hit list,
with the precision at each: true pairs / (true pairs + different-fold hits).
A true pair here is a hit in the query's superfamily (same family or not). Fold c.37 holds
only superfamily c.37.1, so no hit is "same fold, other superfamily".

The counts files have one row every 100 hits. "When it has passed N different-fold hits"
is read off the last row with at most N of them, so it can be short by up to 100 hits. The
count before the first different-fold hit is exact (the counts file keeps that row).

The pattern only "searches" with the 238 queries that have it; every other search uses all
344. The comparison asks what a search finds at the same number of wrong hits, whichever
queries they come from.

Inputs
  --counts  folder of <name>.c.37.1.counts.tsv from `make ploop-counts-sbatch` in
            nextflow-runs/scope40-hitlists (bin/scope40_curves.py --query-superfamily c.37.1):
            n_hits, score, fp, tp_family, tp_superfamily, tp_fold. Names as in
            scripts/scope40_roc_curves.py, plus kmerseek040_shuffled.<setting> for kmerseek
            0.4.0 run with dipeptide-shuffled queries.
  tables/scope40_ploop_regex_patterns.tsv  the pattern's row: 238 c.37.1 domains and 441
            domains in all have it, so 238 x 237 true pairs and 238 x 203 different-fold
            pairs. --pattern-true and --pattern-different-fold replace these.

Outputs
  tables/scope40_ploop_equal_false_hits.tsv         one row per search
  tables/scope40_ploop_equal_false_hits_curves.tsv  search, different-fold hits, true pairs:
                                                    the lines of the figure
  figures/scope40_ploop_equal_false_hits.{svg,png}

Usage
  scope40_ploop_equal_false_hits.py --counts <dir>
  scope40_ploop_equal_false_hits.py              redraw the figure from the two tables
"""

import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402
from scope40_roc_curves import TOOLS  # noqa: E402  (display name, colour, line style)

SUPERFAMILY = "c.37.1"
PATTERN = "[AG].{4}GK[ST]"
PATTERN_LABEL = "PROSITE P-loop pattern PS00017"
PATTERNS_TABLE = REPO / "tables" / "scope40_ploop_regex_patterns.tsv"
STEM = "scope40_ploop_equal_false_hits"
# file name prefix -> (kmerseek version, queries)
KMERSEEK = {
    "kmerseek": ("kmerseek 0.5.0", "real"),
    "kmerseek040": ("kmerseek 0.4.0", "real"),
    "kmerseek040_shuffled": ("kmerseek 0.4.0", "shuffled"),
}
X_MAX_TIMES_PATTERN = (
    2  # the figure's x axis ends at this many times the pattern's count
)
MAX_POINTS = 400


def kmerseek_parts(name):
    """(version, real or shuffled queries, alphabet) for a kmerseek search name, else None."""
    prefix, _, rest = name.partition(".")
    if prefix in KMERSEEK and rest:
        return (*KMERSEEK[prefix], rest.split(".")[0])
    return None


def pattern_counts():
    """True and different-fold pairs the pattern reports for the queries of the superfamily."""
    row = (
        pl.read_csv(PATTERNS_TABLE, separator="\t")
        .filter(pl.col("pattern") == PATTERN)
        .row(0, named=True)
    )
    inside, total = row[f"{SUPERFAMILY}_domains_matching"], row["domains_matching"]
    # every other member of the superfamily with the pattern is a true pair; every domain
    # with the pattern outside it is in a different fold, because the fold has one superfamily
    return inside * (inside - 1), inside * (total - inside)


def precision(true, fp):
    return None if true + fp == 0 else round(true / (true + fp), 4)


def collect(counts_dir, n_true, n_fp):
    suffix = f".{SUPERFAMILY}.counts.tsv"
    paths = sorted(counts_dir.glob(f"*{suffix}"))
    if not paths:
        sys.exit(f"no *{suffix} in {counts_dir}")
    rows, curves = [], []
    for path in paths:
        name = path.name[: -len(suffix)]
        assert name in TOOLS or kmerseek_parts(name), f"unknown search name {name}"
        # types given, because a search with no hit leaves a file with only the header line
        types = {
            "score": pl.Float64,
            **{
                k: pl.Int64
                for k in ("n_hits", "fp", "tp_family", "tp_superfamily", "tp_fold")
            },
        }
        c = pl.read_csv(path, separator="\t", schema_overrides=types).with_columns(
            (pl.col("tp_family") + pl.col("tp_superfamily")).alias("true")
        )
        for col in ("n_hits", "fp", "true"):  # running counts never go down
            assert c[col].is_sorted(), (name, col)
        zero = c.filter(pl.col("fp") == 0).tail(1)
        at = c.filter(pl.col("fp") <= n_fp).tail(1)
        end = c.tail(1)
        true_zero = zero["true"].item() if zero.height else 0
        true_at, fp_at, hits_at = (
            (at["true"].item(), at["fp"].item(), at["n_hits"].item())
            if at.height
            else (0, 0, 0)
        )
        true_end, fp_end, hits_end = (
            (end["true"].item(), end["fp"].item(), end["n_hits"].item())
            if end.height
            else (0, 0, 0)
        )
        reached = fp_end >= n_fp
        parts = kmerseek_parts(name)
        rows.append(
            {
                "search": name,
                "tool": parts[0] if parts else TOOLS[name][0],
                "queries": parts[1] if parts else "real",
                "true_pairs_before_first_different_fold_hit": true_zero,
                "passes_the_pattern_s_different_fold_count": reached,
                "true_pairs_at_pattern_s_different_fold_count": true_at,
                "different_fold_hits_at_that_row": fp_at,
                "hits_at_that_row": hits_at,
                "precision_at_pattern_s_different_fold_count": precision(
                    true_at, fp_at
                ),
                "true_pairs_at_end": true_end,
                "different_fold_hits_at_end": fp_end,
                "hits_at_end": hits_end,
                "precision_at_end": precision(true_end, fp_end),
                "pattern_true_pairs": n_true,
                "pattern_different_fold_pairs": n_fp,
                "pattern_precision": precision(n_true, n_fp),
                "true_pairs_minus_pattern_s": true_at - n_true if reached else None,
            }
        )
        # the line of the figure: from before the first different-fold hit to the x limit
        line = pl.concat(
            [
                pl.DataFrame(
                    {"fp": [0], "true": [true_zero]},
                    schema={"fp": pl.Int64, "true": pl.Int64},
                ),
                c.filter(pl.col("fp") > 0).select("fp", "true"),
            ]
        )
        line = line.filter(pl.col("fp") <= X_MAX_TIMES_PATTERN * n_fp)
        if line.height > MAX_POINTS:
            step = -(-line.height // MAX_POINTS)
            line = pl.concat([line.gather_every(step), line.tail(1)]).unique(
                maintain_order=True
            )
        curves.append(
            line.select(
                pl.lit(name).alias("search"),
                pl.col("fp").alias("different_fold_hits"),
                pl.col("true").alias("true_pairs"),
            )
        )
    return (
        pl.DataFrame(rows).sort(
            "true_pairs_at_pattern_s_different_fold_count", descending=True
        ),
        pl.concat(curves),
    )


def draw(summary, curves, figure):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    pf.use_style()
    n_true = summary["pattern_true_pairs"][0]
    n_fp = summary["pattern_different_fold_pairs"][0]
    x_max = X_MAX_TIMES_PATTERN * n_fp
    group_colour = [
        pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")
    ]
    names = summary["search"].to_list()
    tools = [n for n in TOOLS if n in names]
    kmerseek = sorted(n for n in names if kmerseek_parts(n))
    versions = sorted(
        {kmerseek_parts(n)[0] for n in kmerseek}, reverse=True
    )  # newest first
    panels = versions or [None]
    stops_early = set(
        summary.filter(pl.col("different_fold_hits_at_end") < x_max)["search"]
    )

    def style(name):
        if name in TOOLS:
            _, colour, ls = TOOLS[name]
            return dict(color=colour, linestyle=ls, linewidth=1, zorder=3)
        _, queries, alphabet = kmerseek_parts(name)
        return dict(
            color=group_colour[alphabet_size_group(alphabet)],
            linewidth=0.5,
            alpha=0.8,
            zorder=2,
            linestyle="-" if queries == "real" else ":",
        )

    fig, axs = pf.figure(
        pf.TWO_COLUMN_MM, 85, ncols=len(panels), sharey=True, squeeze=False
    )
    axs = axs[0]
    thousands = FuncFormatter(lambda v, _: f"{int(v):,}")
    y_max = n_true
    any_stop = False
    for ax, version in zip(axs, panels):
        shown = [
            n for n in kmerseek if kmerseek_parts(n)[0] == version
        ] + tools  # other tools on top
        for name in shown:
            c = curves.filter(pl.col("search") == name)
            if not c.height:
                continue
            ax.plot(c["different_fold_hits"], c["true_pairs"], **style(name))
            y_max = max(y_max, c["true_pairs"].max())
            if name in stops_early:  # the hit list ends inside the plot
                any_stop = True
                ax.plot(
                    c["different_fold_hits"][-1],
                    c["true_pairs"][-1],
                    marker="o",
                    markersize=2,
                    color=style(name)["color"],
                    linestyle="none",
                    zorder=4,
                )
        ax.plot(
            n_fp,
            n_true,
            marker="D",
            markersize=5,
            markerfacecolor=pf.OKABE_ITO["yellow"],
            markeredgecolor="black",
            markeredgewidth=0.8,
            linestyle="none",
            zorder=5,
            clip_on=False,
        )
        ax.annotate(
            f"{n_true:,} true pairs,\n{n_fp:,} different-fold hits",
            (n_fp, n_true),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=5,
            zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
        )
        ax.set_xlim(0, x_max)
        ax.xaxis.set_major_formatter(thousands)
        ax.yaxis.set_major_formatter(thousands)
        ax.set_xlabel("Different-fold hits passed")
        if version:
            ax.set_title(f"{version} and the other tools", loc="center")
    for ax in axs:
        ax.set_ylim(0, y_max * 1.08)
    axs[0].set_ylabel("True pairs reached\n(same superfamily, 344 P-loop queries)")
    if len(panels) > 1:
        for ax, letter in zip(axs, "abcdef"):
            pf.panel_label(ax, letter)

    handles = [
        Line2D(
            [],
            [],
            marker="D",
            markersize=5,
            markerfacecolor=pf.OKABE_ITO["yellow"],
            markeredgecolor="black",
            markeredgewidth=0.8,
            linestyle="none",
            label=PATTERN_LABEL,
        )
    ]
    handles += [
        Line2D(
            [],
            [],
            color=TOOLS[n][1],
            linestyle=TOOLS[n][2],
            linewidth=1,
            label=TOOLS[n][0],
        )
        for n in tools
    ]
    present = {alphabet_size_group(kmerseek_parts(n)[2]) for n in kmerseek}
    for g, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        if g in present:
            size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
            handles.append(
                Line2D(
                    [],
                    [],
                    color=group_colour[g],
                    linewidth=0.5,
                    alpha=0.8,
                    label=f"kmerseek, alphabet with {size}",
                )
            )
    if any(kmerseek_parts(n)[1] == "shuffled" for n in kmerseek):
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                linewidth=0.5,
                linestyle=":",
                label="kmerseek, queries shuffled (in its alphabet's colour)",
            )
        )
    if any_stop:
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                marker="o",
                markersize=2,
                linestyle="none",
                label="a search's hit list ends",
            )
        )
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, figure)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--counts",
        type=Path,
        help="folder of <name>.c.37.1.counts.tsv; without it, redraw from the tables",
    )
    ap.add_argument(
        "--pattern-true",
        type=int,
        help="true pairs the pattern reports (default: from the patterns table)",
    )
    ap.add_argument(
        "--pattern-different-fold",
        type=int,
        help="different-fold pairs the pattern reports",
    )
    ap.add_argument(
        "--tables",
        type=Path,
        default=REPO / "tables",
        help="folder the two tables go to",
    )
    ap.add_argument(
        "--figures",
        type=Path,
        default=REPO / "figures",
        help="folder the figure goes to",
    )
    a = ap.parse_args()
    table, curves_table = a.tables / f"{STEM}.tsv", a.tables / f"{STEM}_curves.tsv"
    if a.counts:
        n_true, n_fp = pattern_counts()
        n_true = a.pattern_true if a.pattern_true is not None else n_true
        n_fp = (
            a.pattern_different_fold if a.pattern_different_fold is not None else n_fp
        )
        print(
            f"{PATTERN_LABEL}, {SUPERFAMILY} queries: {n_true:,} true pairs, {n_fp:,} different-fold pairs"
        )
        summary, curves = collect(a.counts, n_true, n_fp)
        a.tables.mkdir(parents=True, exist_ok=True)
        summary.write_csv(table, separator="\t")
        curves.write_csv(curves_table, separator="\t")
    else:
        summary = pl.read_csv(table, separator="\t")
        curves = pl.read_csv(curves_table, separator="\t")
    draw(summary, curves, a.figures / STEM)
    short = summary.filter(~pl.col("passes_the_pattern_s_different_fold_count"))
    for r in short.iter_rows(named=True):
        print(
            f"{r['search']} ends before the pattern's different-fold count: "
            f"{r['true_pairs_at_end']:,} true pairs, {r['different_fold_hits_at_end']:,} different-fold hits"
        )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=60):
        print(
            summary.select(
                "search",
                "true_pairs_before_first_different_fold_hit",
                "true_pairs_at_pattern_s_different_fold_count",
                "precision_at_pattern_s_different_fold_count",
                "true_pairs_at_end",
                "different_fold_hits_at_end",
                "pattern_true_pairs",
            )
        )


if __name__ == "__main__":
    main()
