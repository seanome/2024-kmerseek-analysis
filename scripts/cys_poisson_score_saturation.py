"""How often the region Poisson score runs out of floating-point room.

kmerseek computes a region's score as -log10 of a Poisson survival probability, and it
computes that probability in linear space first. The smallest number a 64-bit float holds
without losing precision is 2.2250738585072014e-308, so any probability below that
underflows, and every one of those regions comes out with the same score,
-log10(2.2250738585072014e-308) = 307.6526555685888. The score stops separating them.

That matters for notebook 365, because its top-10 lists are ranked on this score with
`n_shared_kmers` as the only tiebreak. Where the score has hit the floor, the order is
whatever the tiebreak says, and the rest of the list is a draw from a tied block of
targets.

This measures, for every finished setting of the phylum run, what share of the top-10 rows
sit exactly at that floor and how large the tied blocks are. It writes
tables/cys_frameworks/poisson_score_saturation.csv and
figures/365_poisson_score_saturation_phylum_run_swissprot.{png,pdf}.

Run from the repository root:
    python scripts/cys_poisson_score_saturation.py
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))

import pubfig as pf  # noqa: E402

pf.use_style()

# -log10 of the smallest normal 64-bit float. Every underflowed probability lands here.
F64_FLOOR = 2.2250738585072014e-308
CEILING = -math.log10(F64_FLOOR)

# The length of the list the notebook scores. A tied block larger than this means part of
# the list is a random draw from the tie.
TOP_N = 10

DATA = Path(
    os.environ.get("CYS_PHYLUM_DIR", Path.home() / "data/cys-frameworks/phylum")
)
REPO = Path(__file__).resolve().parent.parent
TABLES = REPO / "tables/cys_frameworks"
FIGURES = REPO / "figures"

# The two alphabets the phylum run searched, and what each letter stands for. Both give
# cysteine a letter of its own; they differ in what the remaining letters are.
ALPHABET_CLASSES = {
    "cys2": "C | ADEFGHIKLMNPQRSTVWY",
    "cys_hp3": "C | AFILMPVWY | DEGHKNQRST",
}
COLOUR = {"cys2": pf.OKABE_ITO["vermillion"], "cys_hp3": pf.OKABE_ITO["reddish_purple"]}

# The order notebook 365 reports the clades in, so figure and text agree.
CLADE_ORDER = ["Arthropoda", "Cnidaria", "Mollusca"]


def measure() -> pl.DataFrame:
    """One row per finished setting: share at the floor, and tied-block sizes."""
    rows = []
    for path in sorted(DATA.glob("phylum.*.top10.parquet")):
        match = re.match(r"phylum\.(\w+)\.(\w+)\.k(\d+)\.top10\.parquet", path.name)
        if match is None:
            raise ValueError(f"cannot read a clade, alphabet and k from {path.name}")
        hits = pl.read_parquet(path)
        score = hits["best_region_poisson_score"].to_numpy().astype(float)
        at_floor = np.isclose(score, CEILING)
        rows.append(
            {
                "clade": match[1],
                "alphabet": match[2],
                "ksize": int(match[3]),
                "n_rows": hits.height,
                "n_at_floor": int(at_floor.sum()),
                "frac_at_floor": float(at_floor.mean()),
                "n_distinct_scores": int(np.unique(np.round(score, 9)).size),
                "median_n_tied": float(hits["n_tied"].median()),
                "max_n_tied": int(hits["n_tied"].max()),
                "frac_rows_tied_over_10": float((hits["n_tied"] > TOP_N).mean()),
            }
        )
    if not rows:
        raise SystemExit(f"no top10 parquet files under {DATA}")
    clade_rank = {c: i for i, c in enumerate(CLADE_ORDER)}
    return pl.DataFrame(rows).sort(
        [
            pl.col("clade").replace_strict(clade_rank, default=len(clade_rank)),
            pl.col("alphabet"),
            pl.col("ksize"),
        ]
    )


def draw(table: pl.DataFrame, path_stem: Path) -> None:
    """Two panels: share of rows at the floor, and how large the tied blocks are."""
    rows = table.to_dicts()

    # One y position per setting, a blank row between clades so the groups read apart.
    positions, labels, spans = [], [], {}
    y, previous = 0.0, None
    for row in rows:
        if previous is not None and row["clade"] != previous:
            y += 1.0
        positions.append(y)
        labels.append(f"{row['alphabet']} k{row['ksize']}")
        spans.setdefault(row["clade"], []).append(y)
        previous = row["clade"]
        y += 1.0

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 96, ncols=2, sharey=True)
    ax_floor, ax_tied = axs

    for ax in axs:
        for ypos in positions:
            ax.axhline(ypos, color="#dddddd", lw=0.3, zorder=0)

    seen = set()
    for row, ypos in zip(rows, positions):
        colour = COLOUR[row["alphabet"]]
        name = f"{row['alphabet']} ({ALPHABET_CLASSES[row['alphabet']]})"
        ax_floor.plot(
            row["frac_at_floor"] * 100,
            ypos,
            "o",
            ms=3,
            color=colour,
            label=name if name not in seen else None,
        )
        seen.add(name)
        ax_tied.plot(row["median_n_tied"], ypos, "o", ms=3, color=colour)
        ax_tied.plot(
            row["max_n_tied"],
            ypos,
            "o",
            ms=3,
            markerfacecolor="none",
            markeredgecolor=colour,
            label="the largest tied block" if "largest" not in seen else None,
        )
        seen.add("largest")

    ax_floor.set_xlim(0, 100)
    ax_floor.set_xticks([0, 25, 50, 75, 100])
    ax_floor.set_xlabel("Top-10 rows whose score sits at the floor (%)")
    ax_floor.set_title(
        "a  One score for every region below the floor\nlower is better", fontsize=6
    )

    ax_tied.set_xscale("log")
    ax_tied.set_xlim(1.5, 2500)
    ax_tied.set_xticks([2, 10, 100, 1000])
    ax_tied.set_xticklabels(["2", "10", "100", "1000"])
    ax_tied.axvline(
        TOP_N, color=pf.GREY, lw=1, ls="--", label="10, the length of the list"
    )
    ax_tied.set_xlabel("Targets sharing one score (median, filled; largest, open)")
    ax_tied.set_title(
        "b  How many targets the 10 are drawn from\nlower is better; the step from 2 to 10"
        " takes as much room as 100 to 1000",
        fontsize=6,
    )

    ax_floor.set_yticks(positions, labels)
    ax_floor.set_ylim(max(positions) + 0.8, -0.8)
    for clade, ys in spans.items():
        ax_floor.annotate(
            clade,
            (0.0, float(np.mean(ys))),
            xycoords=("axes fraction", "data"),
            xytext=(-54, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6,
            fontweight="bold",
            rotation=90,
        )

    ax_floor.annotate(
        "kmerseek 05b4131, 5,121 toxin peptide queries, database Swiss-Prot minus the"
        " query's phylum",
        (0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0, 20),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=5,
    )

    pf.shared_legend(fig, frameon=False, ncol=2)
    pf.save(fig, path_stem, formats=("pdf", "png"))


def main() -> None:
    table = measure()
    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "poisson_score_saturation.csv"
    table.write_csv(out)
    print(f"wrote {out}")
    with pl.Config(tbl_rows=40, tbl_cols=20):
        print(table)
    print(f"\nthe one score every underflowed region gets: {CEILING!r}")
    draw(table, FIGURES / "365_poisson_score_saturation_phylum_run_swissprot")


if __name__ == "__main__":
    main()
