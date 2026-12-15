#!/usr/bin/env python3
"""Does Pr(same) scaled by the two proteins' overlap meet the pilot's rule? (kmerseek PR 173)

The rule, set before the pilot: 0.5 to 2 different-fold hits per query at an E-value
cut-off of 1, on the real SCOPe40 queries, in every search.

Inputs
  tables/scope40_run_fitted_pilot.tsv: the first pilot, Pr(same) counted from the run's
      own residues (`--pr-same-from region`, the default). Has the formula and the fitted
      value only.
  tables/scope40_run_fitted_controls/<search>.real.extended.null_database
      .pr_same_region-scaled.<score>.evalue_check.tsv: the same searches with
      `--pr-same-from region-scaled`, from pilot_run_fitted/controls.sbatch. Scores: run
      (formula), midp (formula, moved halfway toward the value of a run one position
      longer), fitted, fitted_midp.

The same files with pr_same_region-database hold `--pr-same-from region-database`: the
run's own residues with the database's composition as the background. Those with
pr_same_region-length-scaled hold `--pr-same-from region-part-scaled` (kmerseek PR 175; the
patched binary's name, which controls.sbatch writes under the old one): the overlap raised
to the proteins' share of the count. Only their formula scores are
used, since they searched the default index, whose fit was made with `region`.

A search whose region-scaled files are missing (not finished) is left out.

Writes figures/scope40_run_fitted_repair_kmerseek_pr173.{svg,png} and
tables/scope40_run_fitted_repair.tsv.
"""
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

CONTROLS = REPO / "tables" / "scope40_run_fitted_controls"
PILOT = REPO / "tables" / "scope40_run_fitted_pilot.tsv"
TABLE = REPO / "tables" / "scope40_run_fitted_repair.tsv"
FIGURE = REPO / "figures" / "scope40_run_fitted_repair_kmerseek_pr173"
SEARCHES = {
    "protein20.k4.c_max": "protein20, k=4",
    "hsdm17.k4.c_max": "hsdm17, k=4",
    "hp_thomas_dill2.k16.c2": "hp_thomas_dill2, k=16",
}
SCORES = {
    "run": "formula",
    "midp": "formula, mid-p",
    "fitted": "fitted",
    "fitted_midp": "fitted, mid-p",
}
DEFAULT = "run's own residues (default)"
SCALED = "run's own residues × the proteins' overlap"
DATABASE = "run's own residues, database composition as background"
LENGTH_SCALED = "run's own residues × the overlap, fading as the run grows"
# --pr-same-from value: legend name
SETTINGS = {"region-scaled": SCALED, "region-length-scaled": LENGTH_SCALED,
            "region-database": DATABASE}
# region-length-scaled searches read the default index, whose fit was made with `region`,
# so only its formula scores are its own (kmerseek PR 175).
FORMULA_ONLY = {"region-length-scaled"}
RULE = (0.5, 2.0)


def scaled_path(search: str, score: str, setting: str) -> Path:
    stem = f"{search}.real.extended.null_database.pr_same_{setting}"
    return CONTROLS / f"{stem}.{score}.evalue_check.tsv"


def default_rows() -> pl.DataFrame:
    return (
        pl.read_csv(PILOT, separator="\t")
        .filter((pl.col("filters") == "as in the 0.5.0 run") & (pl.col("cutoff") == 1.0))
        .select(
            "search",
            pl.col("column").alias("score"),
            pl.lit(DEFAULT).alias("pr_same_from"),
            "n_fp",
            pl.col("fp_per_query").alias("different_fold_hits_per_query"),
        )
    )


def scaled_rows() -> pl.DataFrame:
    frames = []
    for search in SEARCHES:
        for setting, name in SETTINGS.items():
            for score in SCORES:
                if setting in FORMULA_ONLY and score.startswith("fitted"):
                    continue
                path = scaled_path(search, score, setting)
                if path.exists():
                    frames.append(rule_row(path, search, score, name))
    return pl.concat(frames)


def rule_row(path: Path, search: str, score: str, name: str) -> pl.DataFrame:
    row = pl.read_csv(path, separator="\t").filter((pl.col("reported_evalue") - 1.0).abs() < 1e-9)
    return row.select(
        pl.lit(search).alias("search"),
        pl.lit(score).alias("score"),
        pl.lit(name).alias("pr_same_from"),
        "n_fp",
        pl.col("measured_fp_per_query").alias("different_fold_hits_per_query"),
    )


def load() -> pl.DataFrame:
    scaled = scaled_rows()
    done = scaled["search"].unique().to_list()
    table = pl.concat([default_rows().filter(pl.col("search").is_in(done)), scaled])
    low, high = RULE
    return table.with_columns(
        pl.col("different_fold_hits_per_query").is_between(low, high).alias("meets_rule")
    )


def draw_panel(ax, rows: pl.DataFrame, title: str) -> None:
    ax.axvspan(*RULE, color=pf.OKABE_ITO["bluish_green"], alpha=0.18, lw=0,
               label="the rule: 0.5 to 2 different-fold hits per query")
    order = list(SCORES)
    for name, colour, marker, dy in (
        (DEFAULT, pf.GREY, "s", -0.3),
        (SCALED, pf.OKABE_ITO["blue"], "o", -0.1),
        (LENGTH_SCALED, pf.OKABE_ITO["reddish_purple"], "^", 0.1),
        (DATABASE, pf.OKABE_ITO["vermillion"], "D", 0.3),
    ):
        part = rows.filter(pl.col("pr_same_from") == name)
        ys = [order.index(s) + dy for s in part["score"]]
        ax.plot(part["different_fold_hits_per_query"], ys, ls="", marker=marker, ms=3.5,
                color=colour, label=f"Pr(same) from the {name}")
        for x, y in zip(part["different_fold_hits_per_query"], ys):
            ax.annotate(f"{x:.2f}", (x, y), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=5, color=colour)
    ax.set_xscale("log")
    ax.set_xlim(0.06, 3)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_ylim(len(order) - 0.5, -0.75)
    ax.set_yticks(range(len(order)), [SCORES[s] for s in order])
    ax.grid(axis="y", lw=0.3, color="#dddddd")
    ax.set_axisbelow(True)
    ax.set_xlabel("Different-fold hits per query\nat an E-value cut-off of 1")
    ax.text(0.98, 0.99, f"kmerseek {title}", transform=ax.transAxes, va="top", ha="right")


def main() -> None:
    table = load()
    table.write_csv(TABLE, separator="\t", float_precision=4)
    searches = [s for s in SEARCHES if s in table["search"].unique().to_list()]
    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 70, ncols=len(searches), sharey=True)
    for ax, search in zip(axs, searches):
        draw_panel(ax, table.filter(pl.col("search") == search), SEARCHES[search])
    axs[0].set_ylabel("Run E-value")
    pf.shared_legend(fig, ncol=1)
    for ax, letter in zip(axs, "abc"):
        pf.panel_label(ax, letter)
    pf.save(fig, str(FIGURE))
    print(table)


if __name__ == "__main__":
    main()
