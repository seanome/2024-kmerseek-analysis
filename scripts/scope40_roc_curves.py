"""SCOPe40: the curves behind the mean sensitivities, for every tool and kmerseek search.

Top row (a-c), as in the Foldseek paper's Fig. 2: per query, the share of true relatives
ranked above the query's first different-fold hit (sensitivity up to the first false
positive), with the 5,713 queries of the Foldseek paper's score file sorted from highest to
lowest. Counts of relatives follow the Foldseek benchmark script: family = tp_family / famn;
superfamily = tp_superfamily / (sfn + 1 - famn); fold = tp_fold / (foldn + 1 - sfn).

Bottom row (d-f): precision against recall over all hits of a search, ranked by score.
Only searches that have a precision_recall file are drawn; a note in the figure names them
while some searches have none.

Inputs (--collect)
  --curves  folder of <name>.per_query.parquet (one row per query: query, famn, sfn, foldn,
            tp_family, tp_superfamily, tp_fold) and, for some names,
            <name>.precision_recall.tsv (n_hits, score, precision_<level>, recall_<level>;
            rows in order of decreasing score rank). Names: foldseek, foldseek_tm,
            3di_sensitive, 3di_exact, tea_sensitive, tea_exact, mmseqs2,
            kmerseek040.<alphabet>.k<k>.<setting> (kmerseek 0.4.0) and
            kmerseek.<alphabet>.k<k>.<setting> (kmerseek 0.5.0).
  --paper   data/tea_scope40_rocx_files: foldseek.rocx gives the 5,713 queries.

Outputs
  tables/scope40_roc_curves.tsv    curve, name, level, x, y; each curve cut to at most
                                   500 points, first and last kept
  figures/scope40_roc_curves.{svg,png}

Without --collect the figure is redrawn from the table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_roc_curves.tsv"
FIGURE = REPO / "figures" / "scope40_roc_curves"
PAPER = REPO / "data" / "tea_scope40_rocx_files"
PAPER_FALLBACK = Path("/Users/olga/code/2024-kmerseek-analysis/data/tea_scope40_rocx_files")
LEVELS = ["family", "superfamily", "fold"]
N_QUERIES = 5713
MAX_POINTS = 500
SENSITIVITY = "sensitivity_to_first_fp"
PRECISION_RECALL = "precision_recall"
# file name -> display name, colour, line style
TOOLS = {
    "foldseek": ("Foldseek", "black", "-"),
    "foldseek_tm": ("Foldseek-TM", "black", "--"),
    "3di_sensitive": ("3Di sensitive", pf.GREY, "-"),
    "3di_exact": ("3Di exact", pf.GREY, "--"),
    "tea_sensitive": ("TEA sensitive", pf.OKABE_ITO["vermillion"], "-"),
    "tea_exact": ("TEA exact", pf.OKABE_ITO["vermillion"], "--"),
    "mmseqs2": ("MMseqs2", pf.OKABE_ITO["sky_blue"], "-"),
}
# file name prefix -> version label
KMERSEEK = {"kmerseek040": "kmerseek 0.4.0", "kmerseek": "kmerseek 0.5.0"}


def read_rocx(path):
    """A paper score file; some are tab-separated and some comma-separated."""
    sep = "," if "," in path.open().readline() else "\t"
    return pl.read_csv(path, separator=sep)


def kmerseek_parts(name):
    """(version label, alphabet) for a kmerseek search name, else None."""
    prefix, _, rest = name.partition(".")
    if prefix in KMERSEEK and rest:
        return KMERSEEK[prefix], rest.split(".")[0]
    return None


def thin(x, y):
    """At most MAX_POINTS points of a curve, first and last kept."""
    n = len(x)
    if n <= MAX_POINTS:
        return x, y
    i = np.unique(np.linspace(0, n - 1, MAX_POINTS).round().astype(int))
    return x[i], y[i]


def collect(curves_dir, paper_dir):
    ref = read_rocx(paper_dir / "foldseek.rocx")["NAME"]
    assert ref.n_unique() == N_QUERIES, ref.n_unique()
    frames, means = [], []
    suffix = ".per_query.parquet"
    for path in sorted(curves_dir.glob(f"*{suffix}")):
        name = path.name[: -len(suffix)]
        assert name in TOOLS or kmerseek_parts(name), f"unknown search name {name}"
        d = pl.read_parquet(path).filter(pl.col("query").is_in(ref.implode()))
        assert d.height == N_QUERIES and d["query"].n_unique() == N_QUERIES, (name, d.height)
        d = d.with_columns(
            family=pl.col("tp_family") / pl.col("famn"),
            superfamily=pl.col("tp_superfamily") / (pl.col("sfn") + 1 - pl.col("famn")),
            fold=pl.col("tp_fold") / (pl.col("foldn") + 1 - pl.col("sfn")),
        )
        mean = {}
        for lv in LEVELS:
            s = d[lv].to_numpy().astype(float)
            assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1, (name, lv, s.min(), s.max())
            mean[lv] = s.mean()
            y = np.sort(s)[::-1]
            x = np.arange(1, N_QUERIES + 1) / N_QUERIES
            x, y = thin(x, y)
            frames.append(pl.DataFrame({"curve": SENSITIVITY, "name": name, "level": lv, "x": x, "y": y}))
        means.append(dict(name=name, **mean))
        pr_path = curves_dir / f"{name}.precision_recall.tsv"
        if pr_path.exists():
            pr = pl.read_csv(pr_path, separator="\t", null_values=["NaN", "nan", ""])
            for lv in LEVELS:
                p = pr.select(x=pl.col(f"recall_{lv}").cast(pl.Float64), y=pl.col(f"precision_{lv}").cast(pl.Float64))
                p = p.filter(pl.col("y").is_not_null() & pl.col("y").is_not_nan() & pl.col("x").is_not_null())
                x, y = thin(p["x"].to_numpy(), p["y"].to_numpy())
                frames.append(pl.DataFrame({"curve": PRECISION_RECALL, "name": name, "level": lv, "x": x, "y": y}))
    out = pl.concat(frames).with_columns(pl.col("x").round(5), pl.col("y").round(5))
    TABLE.parent.mkdir(exist_ok=True)
    out.write_csv(TABLE, separator="\t")
    print(f"Mean sensitivity up to the first false positive, {N_QUERIES:,} queries")
    with pl.Config(tbl_rows=-1, float_precision=3):
        print(pl.DataFrame(means))
    return out


def join_words(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def draw(t):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pf.use_style()
    group_colour = [pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")]
    names = t["name"].unique().to_list()
    kmerseek = sorted(n for n in names if kmerseek_parts(n))
    tools = [n for n in TOOLS if n in names]

    def style(name):
        if name in TOOLS:
            _, colour, ls = TOOLS[name]
            return dict(color=colour, linestyle=ls, linewidth=1, zorder=3)
        colour = group_colour[alphabet_size_group(kmerseek_parts(name)[1])]
        return dict(color=colour, linestyle="-", linewidth=0.5, alpha=0.8, zorder=2)

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 115, nrows=2, ncols=3)
    rows = [
        (SENSITIVITY, "Fraction of queries", "Sensitivity up to the\nfirst false positive"),
        (PRECISION_RECALL, "Recall", "Precision"),
    ]
    letters = iter("abcdef")
    for row, (curve, xlabel, ylabel) in zip(axs, rows):
        for ax, lv in zip(row, LEVELS):
            sub = t.filter((pl.col("curve") == curve) & (pl.col("level") == lv))
            for name in kmerseek + tools:  # kmerseek first, the other tools on top
                c = sub.filter(pl.col("name") == name)
                if c.height:
                    ax.plot(c["x"], c["y"], **style(name))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_xlabel(xlabel)
            ax.set_title(lv.capitalize(), loc="center")
            pf.panel_label(ax, next(letters))
        row[0].set_ylabel(ylabel)

    # a note while some searches have no precision and recall yet
    with_pr = set(t.filter(pl.col("curve") == PRECISION_RECALL)["name"].unique())
    if set(names) - with_pr:
        shown = [TOOLS[n][0] for n in tools if n in with_pr]
        versions = sorted({kmerseek_parts(n)[0] for n in kmerseek if n in with_pr})
        if all(n in with_pr for n in ("3di_sensitive", "3di_exact")):
            shown = [s for s in shown if not s.startswith("3Di")] + ["3Di"]
        shown += versions
        text = f"Precision and recall (d-f):\n{join_words(shown)} only so far" if shown else "Precision and recall: none so far"
        axs[1, 2].text(0.97, 0.95, text, transform=axs[1, 2].transAxes, fontsize=5, color="#666666",
                       ha="right", va="top")

    handles = [Line2D([], [], color=TOOLS[n][1], linestyle=TOOLS[n][2], linewidth=1, label=TOOLS[n][0]) for n in tools]
    for version in sorted({kmerseek_parts(n)[0] for n in kmerseek}):
        present = {alphabet_size_group(kmerseek_parts(n)[1]) for n in kmerseek if kmerseek_parts(n)[0] == version}
        for g, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
            if g in present:
                size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
                handles.append(Line2D([], [], color=group_colour[g], linewidth=0.5, alpha=0.8,
                                      label=f"{version}, alphabet with {size}"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--curves", type=Path)
    ap.add_argument("--paper", type=Path, default=PAPER if PAPER.exists() else PAPER_FALLBACK)
    a = ap.parse_args()
    t = collect(a.curves, a.paper) if a.collect else pl.read_csv(TABLE, separator="\t")
    draw(t)
    print(t.group_by("curve").agg(pl.col("name").n_unique().alias("searches"), pl.len().alias("points")).sort("curve"))


if __name__ == "__main__":
    main()
