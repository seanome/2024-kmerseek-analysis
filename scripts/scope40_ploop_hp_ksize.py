"""SCOPe40, P-loop queries: does a longer k help the hydrophobic-polar alphabets?

Question: for the 344 SCOPe40 query domains of the superfamily "P-loop containing
nucleoside triphosphate hydrolases" (c.37.1), does kmerseek 0.5.0 with a hydrophobic-polar
alphabet find more true pairs when k goes up from 15-17 to 20-30?

For each search, the hits of all 344 queries are pooled and sorted by the search's score.
A true pair is a hit in the query's superfamily (same family or not); fold c.37 holds only
this superfamily, so every other hit counted here is in a different fold. There are
344 x 343 = 117,992 true pairs to find. This script reads, for each search, how many true
pairs it has reached
  before its first different-fold hit,
  when it has passed 1,000 and 10,000 different-fold hits, and
  at the end of its hit list,
and the share of all reported hits that are true at the end.

Read-offs "at N different-fold hits" use the last row of the counts file with at most N
of them. The counts files keep one row every 100 hits, so such a read-off can be up to 100
hits short. It is left empty when the whole hit list has fewer than N different-fold hits.
The count before the first different-fold hit is exact (the counts file keeps that row).

Settings: every search at k 20 to 30 uses setting c2. At k 15 to 17 two alphabets use
another setting (hp_lehninger_c_nonpolar2 k 15: c_max; hp_pbotc_1st_ed2 k 17: c_opt), as
recorded in the setting column. hp_lehninger_hpc3 has no k 30 search.

Shuffled queries are the chance control: kmerseek 0.4.0 with hp_thomas_dill2 at k 16 and
18, and kmerseek 0.5.0 with hp_kyte_doolittle2 at k 20. The kmerseek 0.4.0 searches with
real queries are in the table but not in the figure.

bits_per_kmer_upper_limit is k x log2(number of letters), the most a k-mer could carry if
every letter were equally common. A 2-letter k-mer of k 17, 22, 26 and 30 has about the
same upper limit as a protein20 k-mer of k 4, 5, 6 and 7 (k x log2(20) = 17.3, 21.6, 25.9,
30.3 bits).

The chance line of panel c: 343 of the 15,176 other domains of the database are P-loop
domains, so a random target is a true pair 2.3% of the time (CHANCE_TRUE, CHANCE_ALL).

Inputs
  --counts  one or more folders of <run>.<alphabet>.k<k>.<setting>.c.37.1.counts.tsv from
            nextflow-runs/scope40-hitlists (bin/scope40_curves.py --query-superfamily
            c.37.1): n_hits, score, fp, tp_family, tp_superfamily, tp_fold. Only files
            named kmerseek*.hp_* are read. <run> is kmerseek (0.5.0), kmerseek_shuffled
            (0.5.0, shuffled queries), kmerseek040 (0.4.0) or kmerseek040_shuffled.

Outputs
  tables/scope40_ploop_hp_ksize.tsv   one row per search
  figures/scope40_ploop_hp_ksize.{svg,png}

Usage
  scope40_ploop_hp_ksize.py --counts <dir> [<dir> ...]
  scope40_ploop_hp_ksize.py              redraw the figure from the table
"""

import argparse
import math
import re
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

SUPERFAMILY = "c.37.1"
STEM = "scope40_ploop_hp_ksize"
N_QUERIES = 344
ALL_TRUE_PAIRS = N_QUERIES * (N_QUERIES - 1)
CHANCE_TRUE, CHANCE_ALL = 343, 15176  # other P-loop domains / other domains in SCOPe40
HIGHLIGHT = "hp_thomas_dill2"
# file name prefix -> (kmerseek version, queries)
RUNS = {
    "kmerseek": ("0.5.0", "real"),
    "kmerseek_shuffled": ("0.5.0", "shuffled"),
    "kmerseek040": ("0.4.0", "real"),
    "kmerseek040_shuffled": ("0.4.0", "shuffled"),
}
NAME = re.compile(r"(kmerseek\w*)\.(hp_\w+)\.k(\d+)\.(\w+)$")
# 2-letter k -> protein20 k with about the same k x log2(letters)
SAME_BITS_AS_PROTEIN20 = {17: 4, 22: 5, 26: 6, 30: 7}
COLOUR_HIGHLIGHT = pf.OKABE_ITO["blue"]
COLOUR_TWO_LETTERS = "#9CC6E0"  # light tint of the blue
COLOUR_THREE_LETTERS = "#F0C46E"  # light tint of Okabe-Ito orange
PANELS = [
    (
        "true_pairs_before_first_different_fold_hit",
        "True pairs before the first\ndifferent-fold hit",
    ),
    (
        "true_pairs_at_1000_different_fold_hits",
        "True pairs when 1,000 different-fold\nhits have been passed",
    ),
    (
        "percent_of_hits_true_at_end",
        "Share of reported hits that are true,\nat the end of the list (%)",
    ),
]


def letters(alphabet):
    """Number of letters of an alphabet: the integer that ends its name."""
    return int(re.search(r"(\d+)$", alphabet)[1])


def collect(folders):
    suffix = f".{SUPERFAMILY}.counts.tsv"
    paths = sorted(p for d in folders for p in d.glob(f"kmerseek*.hp_*{suffix}"))
    if not paths:
        sys.exit(f"no kmerseek*.hp_*{suffix} in {[str(d) for d in folders]}")
    # types given, because a search with no hit leaves a file with only the header line
    types = {
        "score": pl.Float64,
        **{
            c: pl.Int64
            for c in ("n_hits", "fp", "tp_family", "tp_superfamily", "tp_fold")
        },
    }
    rows = []
    for path in paths:
        m = NAME.match(path.name[: -len(suffix)])
        assert m and m[1] in RUNS, f"unknown search name {path.name}"
        version, queries = RUNS[m[1]]
        alphabet, k, setting = m[2], int(m[3]), m[4]
        c = pl.read_csv(path, separator="\t", schema_overrides=types).with_columns(
            (pl.col("tp_family") + pl.col("tp_superfamily")).alias("true")
        )
        for col in ("n_hits", "fp", "true"):  # running counts never go down
            assert c[col].is_sorted(), (path.name, col)
        true_end = c["true"][-1] if c.height else 0
        fp_end = c["fp"][-1] if c.height else 0

        def true_at(n):
            """True pairs at the last row with at most n different-fold hits."""
            if fp_end < n:
                return None
            return c.filter(pl.col("fp") <= n)["true"].max()

        rows.append(
            {
                "kmerseek_version": version,
                "queries": queries,
                "alphabet": alphabet,
                "k": k,
                "setting": setting,
                "bits_per_kmer_upper_limit": round(k * math.log2(letters(alphabet)), 2),
                "true_pairs_before_first_different_fold_hit": (
                    c.filter(pl.col("fp") == 0)["true"].max() or 0
                ),
                "true_pairs_at_1000_different_fold_hits": true_at(1000),
                "true_pairs_at_10000_different_fold_hits": true_at(10000),
                "true_pairs_at_end": true_end,
                "different_fold_hits_at_end": fp_end,
                "share_of_hits_true_at_end": (
                    round(true_end / (true_end + fp_end), 4)
                    if true_end + fp_end
                    else None
                ),
                "all_true_pairs": ALL_TRUE_PAIRS,
            }
        )
    keys = [(r["kmerseek_version"], r["queries"], r["alphabet"], r["k"]) for r in rows]
    assert len(set(keys)) == len(keys), "the same search is in two folders"
    return (
        pl.DataFrame(rows, infer_schema_length=None)
        .sort("queries", "alphabet", "k")
        .sort("kmerseek_version", descending=True, maintain_order=True)
    )


def draw(table, figure):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, MultipleLocator

    pf.use_style()
    table = table.with_columns(
        (pl.col("share_of_hits_true_at_end") * 100).alias("percent_of_hits_true_at_end")
    )
    real = table.filter(
        (pl.col("kmerseek_version") == "0.5.0") & (pl.col("queries") == "real")
    )
    shuffled = table.filter(pl.col("queries") == "shuffled")
    alphabets = sorted(set(real["alphabet"]))
    two = [a for a in alphabets if letters(a) == 2 and a != HIGHLIGHT]
    three = [a for a in alphabets if letters(a) == 3]
    assert HIGHLIGHT in alphabets and len(two) + len(three) + 1 == len(alphabets)

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 68, ncols=3)
    for ax, (column, label) in zip(axs, PANELS):
        for group, colour in ((three, COLOUR_THREE_LETTERS), (two, COLOUR_TWO_LETTERS)):
            for alphabet in group:
                d = real.filter(pl.col("alphabet") == alphabet).drop_nulls(column)
                ax.plot(d["k"], d[column], color=colour, linewidth=0.6, zorder=2)
        d = real.filter(pl.col("alphabet") == HIGHLIGHT).drop_nulls(column)
        ax.plot(
            d["k"],
            d[column],
            color=COLOUR_HIGHLIGHT,
            marker="o",
            markersize=2.5,
            zorder=4,
        )
        s = shuffled.drop_nulls(column)
        ax.plot(
            s["k"],
            s[column],
            color=pf.GREY,
            marker="x",
            markersize=4,
            markeredgewidth=0.9,
            linestyle="none",
            zorder=5,  # on top: a chance mark must not hide behind a line
            clip_on=False,
        )
        ax.set_xlim(14.5, 30.5)
        ax.xaxis.set_major_locator(FixedLocator([15, 20, 25, 30]))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.set_ylim(bottom=0)
        ax.set_xlabel("k (letters per k-mer)")
        ax.set_ylabel(label)

    # panel a: the 2-letter k whose upper-limit bits match a protein20 k
    top = axs[0].secondary_xaxis("top")
    top.set_xticks(list(SAME_BITS_AS_PROTEIN20))
    top.set_xticklabels([str(v) for v in SAME_BITS_AS_PROTEIN20.values()])
    top.xaxis.set_minor_locator(FixedLocator([]))
    top.set_xlabel("same bits as protein20 k (2-letter alphabets)", fontsize=6)

    # panel c: chance level, and how few pairs the high shares stand on
    chance = 100 * CHANCE_TRUE / CHANCE_ALL
    axs[2].axhline(chance, color=pf.GREY, linewidth=0.5, linestyle="--", zorder=1)
    k_last = real["k"].max()
    last = real.filter(pl.col("k") == k_last)["true_pairs_at_end"]
    axs[2].text(
        0.04,
        0.97,
        f"at k {k_last}: {last.min()} to {last.max()} true pairs\n"
        f"of {table['all_true_pairs'][0]:,}",
        transform=axs[2].transAxes,
        ha="left",
        va="top",
        fontsize=6,
    )
    for ax, letter in zip(axs, "abc"):
        pf.panel_label(ax, letter, dx_pt=-26)

    def describe(version):
        ks = sorted(shuffled.filter(pl.col("kmerseek_version") == version)["k"])
        return f"{version} at k {' and '.join(str(k) for k in ks)}"

    versions = sorted(set(shuffled["kmerseek_version"]))
    handles = [
        Line2D(
            [],
            [],
            color=COLOUR_HIGHLIGHT,
            marker="o",
            markersize=2.5,
            label=f"{HIGHLIGHT} (2 letters)",
        ),
        Line2D(
            [],
            [],
            color=COLOUR_TWO_LETTERS,
            linewidth=0.6,
            label=f"other 2-letter hydrophobic-polar alphabets ({len(two)})",
        ),
        Line2D(
            [],
            [],
            color=COLOUR_THREE_LETTERS,
            linewidth=0.6,
            label=f"3-letter alphabets: hydrophobic, polar, cysteine ({len(three)})",
        ),
        Line2D(
            [],
            [],
            color=pf.GREY,
            marker="x",
            markersize=4,
            markeredgewidth=0.9,
            linestyle="none",
            label="shuffled queries (chance): kmerseek "
            + ", ".join(describe(v) for v in versions),
        ),
        Line2D(
            [],
            [],
            color=pf.GREY,
            linewidth=0.5,
            linestyle="--",
            label="chance: P-loop share of the database "
            f"({CHANCE_TRUE} of {CHANCE_ALL:,} = {chance:.1f}%)",
        ),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    pf.save(fig, figure)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--counts",
        type=Path,
        nargs="+",
        action="extend",
        help="folders of kmerseek*.hp_*.c.37.1.counts.tsv; without it, redraw from the table",
    )
    ap.add_argument("--tables", type=Path, default=REPO / "tables")
    ap.add_argument("--figures", type=Path, default=REPO / "figures")
    a = ap.parse_args()
    path = a.tables / f"{STEM}.tsv"
    if a.counts:
        a.tables.mkdir(parents=True, exist_ok=True)
        collect(a.counts).write_csv(path, separator="\t")
    # always drawn from the file, so the figure and the table cannot differ
    table = pl.read_csv(
        path, separator="\t", schema_overrides={"kmerseek_version": pl.String}
    )
    draw(table, a.figures / STEM)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=40):
        print(table.drop("all_true_pairs", "bits_per_kmer_upper_limit"))


if __name__ == "__main__":
    main()
