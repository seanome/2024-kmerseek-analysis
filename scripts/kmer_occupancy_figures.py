"""Figures for k-mer occupancy and nullpeptides across kmerseek's 24 alphabets.

Reads results/kmer_occupancy/kmer_occupancy.tsv and kmer_occupancy_summary.tsv and draws
only the databases that have results so far.

    figures/kmer_occupancy_compare_databases.{pdf,svg,png}           (human, Swiss-Prot and
                                                                      UniRef50 in one plot)
    figures/kmer_occupancy_first_nullpeptide_and_half.{pdf,svg,png}  (one panel per database)
    figures/kmer_occupancy_curves.{pdf,svg,png}                      (the detail)

Occupancy: the share of possible k-mers that appear in the database.
Nullpeptides: possible k-mers that never appear in the database.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import pubfig as pf  # noqa: E402
from kmer_occupancy_run import COMPARE, DATABASES, refuse_old_names  # noqa: E402

LABEL = {
    "human": "Human",
    "swissprot": "Swiss-Prot",
    "uniref50": "UniRef50",
    "uniref90": "UniRef90",
    "uniref100": "UniRef100",
}
# UniRef50 is Seanome's Dark Marine. UniRef100 is dark and UniRef90 light, so that UniRef90's
# lines can be seen on UniRef100's wide one, also in simulated colour-blind vision and in grey.
# In grey, Human and UniRef50 look the same, and Swiss-Prot and UniRef90, and Human and
# UniRef100, are hard to tell apart: the captions give the order of the lines. Pink, rose and muted purple are left out, because
# they are the colours of alphabets in the paper's figures. PR 280's plot_suppfig1_24.py uses
# the same Human, Swiss-Prot and UniRef50 colours: change a colour in both.
COLOUR = {
    "human": "#6B4226",
    "swissprot": "#D55E00",
    "uniref50": "#18495A",
    "uniref90": "#4B96D2",
    "uniref100": "#6A3FC4",
}
GUIDE = "#e3e3e3"
# Curves figure: UniRef100 is a wide line under the others, because UniRef90 is the same or at
# most 4.3 percentage points lower and would hide it, or be hidden by it, at the same width.
# It is drawn under the other databases' lines. Made for one database: with two in WIDTH, the
# later one covers the first.
WIDTH = {"uniref100": 1.8}
LINE = 0.9
DASH = (0, (2.5, 1.5))  # the random-letters model
# How much white is mixed into the dashed lines. UniRef100 gets less: with 0.35 its dashes have
# the colour of UniRef90's solid line in red-green colour-blind vision and in grey.
WHITE = {"uniref100": 0.15}
HALF = "#b0b0b0"  # the 50% line of the curves figure
FORMATS = ("pdf", "svg", "png")


def pale(colour, white=0.35):
    """The colour mixed with white: the random-letters model of the same database."""
    return tuple(c + (1 - c) * white for c in to_rgb(colour))


def row_order(summary):
    """Alphabets by n_letters, largest first; ties by name (the SF1 order)."""
    a = summary[["alphabet", "n_letters"]].drop_duplicates()
    a = a.sort_values(["n_letters", "alphabet"], ascending=[False, True])
    return list(a["alphabet"]), dict(zip(a["alphabet"], a["n_letters"]))


def size_group(n):
    return 0 if n == 20 else 1 if n >= 12 else 2 if n >= 4 else 3


def y_positions(order, n_letters, gap=0.8):
    """Rows top to bottom, with a gap between size groups (20; 12-18; 4-8; 2-3 letters)."""
    y, pos, prev = 0.0, {}, None
    for name in order:
        g = size_group(n_letters[name])
        if prev is not None and g != prev:
            y += gap
        pos[name] = y
        y += 1
        prev = g
    return pos


def figure_answer(summary, out):
    order, n_letters = row_order(summary)
    ypos = y_positions(order, n_letters)
    dbs = [d for d in DATABASES if d in set(summary["database"])]
    ks = pd.concat(
        [summary["k_first_nullpeptide"], summary["k_half_occupancy"]]
    ).dropna()
    xlim = (ks.min() / 1.6, ks.max() * 1.6)

    fig, axs = pf.figure(
        pf.TWO_COLUMN_MM, 150, ncols=len(dbs), sharey=True, squeeze=False
    )
    axs = axs[0]
    for ax, db in zip(axs, dbs):
        s = summary[summary["database"] == db].set_index("alphabet")
        c = COLOUR[db]
        for name in order:
            y = ypos[name]
            ax.axhline(y, color=GUIDE, lw=0.3, zorder=0)
            r = s.loc[name]
            k1, kh = r["k_first_nullpeptide"], r["k_half_occupancy"]
            if pd.notna(k1) and pd.notna(kh):
                ax.plot([k1, kh], [y, y], color=c, lw=0.8, zorder=1)
            if pd.notna(kh):
                ax.plot(kh, y, "o", ms=3.2, color=c, mec=c, zorder=3)
                ax.annotate(
                    f"{int(kh)}",
                    (kh, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=5,
                )
            if pd.notna(k1):
                ax.plot(
                    k1,
                    y,
                    "o",
                    ms=5.5 if k1 == kh else 4,
                    mfc="white" if k1 != kh else "none",
                    mec=c,
                    mew=0.8,
                    zorder=2,
                )
                ax.annotate(
                    f"{int(k1)}",
                    (k1, y),
                    xytext=(-4.5, 0),
                    textcoords="offset points",
                    va="center",
                    ha="right",
                    fontsize=5,
                )
            if pd.isna(k1) or pd.isna(kh):
                ax.text(
                    1.0,
                    y,
                    "not reached",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=5,
                    color="#555555",
                )
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ticks = [t for t in (4, 6, 10, 20, 30) if xlim[0] <= t <= xlim[1]]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("k (residues per k-mer)")
        ax.set_title(f"{LABEL[db]}", color="black", pad=3)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([ypos[n] for n in order])
    axs[0].set_yticklabels([f"{n} ({n_letters[n]})" for n in order])
    axs[0].set_ylim(max(ypos.values()) + 0.7, -0.7)
    axs[0].set_ylabel("Alphabet (number of letters)")

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="none",
            mec="black",
            mew=0.8,
            ms=4,
            label="first k with a nullpeptide (a possible k-mer that never appears)",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            color="black",
            ms=3.2,
            label="first k where under half of the possible k-mers appear",
        ),
    ] + [Line2D([], [], color=COLOUR[d], lw=1.5, label=LABEL[d]) for d in dbs]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    pf.save(fig, out, formats=FORMATS)
    plt.close(fig)


def figure_compare(summary, out):
    """One plot: each alphabet is a band holding one line per database, small to large."""
    order, n_letters = row_order(summary)
    dbs = [d for d in COMPARE if d in set(summary["database"])]
    if not dbs:
        print(f"none of {', '.join(COMPARE)} has results; {out.name} not drawn")
        return
    ypos = y_positions(order, n_letters, gap=0.5)
    s = summary.set_index(["alphabet", "database"])
    offsets = [0.0] if len(dbs) == 1 else np.linspace(-0.31, 0.31, len(dbs))
    label = dict(textcoords="offset points", va="center_baseline", fontsize=5)
    fig, ax = pf.figure(pf.TWO_COLUMN_MM, 170)
    for name in order:
        # Hairline between alphabets, so the lines above it read as one group.
        ax.axhline(ypos[name] + 0.5, color=GUIDE, lw=0.3, zorder=0)
        for db, dy in zip(dbs, offsets):
            r, y, c = s.loc[(name, db)], ypos[name] + dy, COLOUR[db]
            k1, kh = r["k_first_nullpeptide"], r["k_half_occupancy"]
            if pd.notna(k1) and pd.notna(kh):
                ax.plot([k1, kh], [y, y], color=c, lw=0.9, zorder=1)
            if pd.notna(k1):
                # When both k are equal, a wider ring around the filled circle shows it.
                ax.plot(
                    k1,
                    y,
                    "o",
                    ms=5.0 if k1 == kh else 3.4,
                    mfc="none" if k1 == kh else "white",
                    mec=c,
                    mew=0.8,
                    zorder=2,
                )
                ax.annotate(
                    f"{int(k1)}", (k1, y), xytext=(-3.5, 0), ha="right", **label
                )
            if pd.notna(kh):
                ax.plot(kh, y, "o", ms=3.4, color=c, mec=c, mew=0.8, zorder=3)
                ax.annotate(f"{int(kh)}", (kh, y), xytext=(3.5, 0), ha="left", **label)
            if pd.isna(k1) or pd.isna(kh):
                ax.text(
                    1.0,
                    y,
                    f"{LABEL[db]}: not reached",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center_baseline",
                    fontsize=5,
                    color="#555555",
                )
    ks = s.loc[(slice(None), dbs), ["k_first_nullpeptide", "k_half_occupancy"]]
    lo, hi = ks.min().min() / 1.12, ks.max().max() * 1.1
    ticks = [t for t in (4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35) if lo <= t <= hi]
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("k (residues per k-mer)")
    ax.set_yticks([ypos[n] for n in order])
    ax.set_yticklabels([f"{n} ({n_letters[n]})" for n in order])
    ax.set_ylim(max(ypos.values()) + 0.6, -0.6)
    ax.set_ylabel("Alphabet (number of letters)")
    ax.tick_params(axis="y", length=0)
    blank = Line2D([], [], ls="none", label=" ")
    marks = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec="black",
            mew=0.8,
            ms=3.4,
            label="first k with a nullpeptide (a possible k-mer that never appears)",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            color="black",
            ms=3.4,
            label="first k where under half of the possible k-mers appear",
        ),
    ]
    colours = [Line2D([], [], color=COLOUR[d], lw=1.5, label=LABEL[d]) for d in dbs]
    marks += [blank] * (len(colours) - len(marks))
    fig.legend(
        handles=colours + marks, loc="outside upper center", ncol=2, frameon=False
    )
    pf.save(fig, out, formats=FORMATS)
    plt.close(fig)


def figure_curves(table, summary, out):
    order, n_letters = row_order(summary)
    dbs = [d for d in DATABASES if d in set(table["database"])]
    # Without UniRef90 no line needs to be wide, and the caption does not explain one.
    width = WIDTH if {"uniref90", "uniref100"} <= set(dbs) else {}
    ncols = 6
    nrows = int(np.ceil(len(order) / ncols))
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 165, nrows=nrows, ncols=ncols, squeeze=False)
    for i, name in enumerate(order):
        ax = axs[i // ncols][i % ncols]
        t = table[table["alphabet"] == name]
        for db in dbs:
            d = t[t["database"] == db].sort_values("k")
            ax.plot(
                d["k"],
                100 * d["occupancy"],
                color=COLOUR[db],
                lw=width.get(db, LINE),
                zorder=2 if db in width else 3,
                # The panel edge would cut the end of a wide line to a wedge.
                clip_on=db not in width,
                solid_capstyle="butt" if db in width else "projecting",
            )
            e = d.dropna(subset=["expected_occupancy_random"])
            ax.plot(
                e["k"],
                100 * e["expected_occupancy_random"],
                color=pale(COLOUR[db], WHITE.get(db, 0.35)),
                lw=0.8,
                ls=DASH,
                zorder=2.5,
            )
        kmax = int(t["k"].max())
        step = 1 if kmax <= 8 else 2 if kmax <= 16 else 5
        ax.set_xlim(1, kmax)
        ax.set_xticks(
            [k for k in range(1, kmax + 1) if k % step == 0 or (k == 1 and step != 2)]
        )
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 50, 100])
        ax.axhline(50, color=HALF, lw=0.5, zorder=0)
        ax.set_title(f"{name} ({n_letters[name]})", fontsize=6, pad=2)
        if i % ncols == 0:
            ax.set_ylabel("Occupancy (%)")
        if i // ncols == nrows - 1:
            ax.set_xlabel("k")
    for j in range(len(order), nrows * ncols):
        axs[j // ncols][j % ncols].set_visible(False)
    handles = [
        Line2D([], [], color="black", lw=LINE, label="solid: measured"),
        Line2D(
            [],
            [],
            color=pale("black"),
            lw=0.8,
            ls=DASH,
            label="dashed, paler: random-letters model, not measured",
        ),
        Line2D([], [], color=HALF, lw=0.5, label="grey: half of the possible k-mers"),
        Line2D([], [], ls="none", label=" "),  # so the databases start a new column
    ]
    handles += [
        Line2D([], [], color=COLOUR[d], lw=width.get(d, LINE), label=LABEL[d])
        for d in dbs
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False)
    pf.save(fig, out, formats=FORMATS)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument("--figures", type=Path, default=REPO / "figures")
    args = p.parse_args(argv)
    refuse_old_names(args.results)
    pf.use_style()
    # Same bytes on every run with the same matplotlib backend: fixed SVG ids and a fixed creation date (1970-01-01).
    plt.rcParams["svg.hashsalt"] = "kmer_occupancy"
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    na = ["NA"]
    table = pd.read_csv(
        args.results / "kmer_occupancy.tsv",
        sep="\t",
        na_values=na,
        keep_default_na=False,
    )
    summary = pd.read_csv(
        args.results / "kmer_occupancy_summary.tsv",
        sep="\t",
        na_values=na,
        keep_default_na=False,
    )
    figure_compare(summary, args.figures / "kmer_occupancy_compare_databases")
    figure_answer(summary, args.figures / "kmer_occupancy_first_nullpeptide_and_half")
    figure_curves(table, summary, args.figures / "kmer_occupancy_curves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
