#!/usr/bin/env python3
"""Does a run E-value of 1 mean one chance hit per query in every alphabet? (kmerseek PR 173;
region-length-scaled from kmerseek PR 175)

Queries: 2,000 human proteins, each shuffled so that its amino-acid pairs are kept
(shuffle_fasta.py --shuffle-k 2 --seed 1). A shuffled protein has no relatives, so every
hit against a real proteome is a chance hit, and an honest E-value of 1 gives 1 chance
hit per query. Databases: the mouse and the yeast reference proteomes. Searches are
exact runs, with no extension and no joining of regions.

Inputs, from pilot_run_fitted/controls.sbatch:
  tables/scope40_run_fitted_controls/<database>.<alphabet>.k<k>.human2000shuffled.exact
      .null_database[.pr_same_<setting>].counts.tsv: number of query-target pairs whose
      smallest E-value is at or under each cut-off.
  ...hits_per_query.tsv: how many queries have 0, 1, 2, ... such pairs, used for the
      standard error.

A search whose files are missing (still running) is left out of the figure and listed
as "not finished" in the table.

Writes figures/proteome_chance_hits_per_query_kmerseek_pr173.{svg,png} and
tables/proteome_chance_hits_per_query.tsv.
"""
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

CONTROLS = REPO / "tables" / "scope40_run_fitted_controls"
TABLE = REPO / "tables" / "proteome_chance_hits_per_query.tsv"
FIGURE = REPO / "figures" / "proteome_chance_hits_per_query_kmerseek_pr173"
N_QUERIES = 2000
# alphabet: (k, number of letters), in groups by number of letters
ALPHABETS = {
    "hp_thomas_dill2": (16, 2),
    "gbmr4": (14, 4),
    "dayhoff6": (9, 6),
    "sdm12": (6, 12),
    "hsdm17": (4, 17),
    "protein20": (4, 20),
}
X = {"hp_thomas_dill2": 0, "gbmr4": 1.4, "dayhoff6": 2.4, "sdm12": 3.8, "hsdm17": 4.8,
     "protein20": 6.2}
DATABASES = {"yeast": "yeast proteome (6,049 proteins)",
             "mouse": "mouse proteome (21,989 proteins)"}
SCORES = {"run": "formula", "midp": "formula, mid-p"}
DEFAULT = "run's own residues (default)"
SCALED = "run's own residues × the proteins' overlap"
DATABASE = "run's own residues, database composition as background"
LENGTH_SCALED = "run's own residues × the overlap, fading as the run's agreeing positions grow"
# --pr-same-from value ("" is the default): legend name, colour, marker, x offset
SETTINGS = {
    "": (DEFAULT, pf.GREY, "s", -0.3),
    "region-scaled": (SCALED, pf.OKABE_ITO["blue"], "o", -0.1),
    "region-length-scaled": (LENGTH_SCALED, pf.OKABE_ITO["reddish_purple"], "^", 0.1),
    "region-database": (DATABASE, pf.OKABE_ITO["vermillion"], "D", 0.3),
}
RULE = (0.5, 2.0)


def stem(database: str, alphabet: str, setting: str) -> Path:
    k = ALPHABETS[alphabet][0]
    name = f"{database}.{alphabet}.k{k}.human2000shuffled.exact.null_database"
    return CONTROLS / (name + (f".pr_same_{setting}" if setting else ""))


def one_search(database: str, alphabet: str, setting: str) -> list[dict]:
    """Chance hits per query at an E-value of 1, with its standard error, per score."""
    base = stem(database, alphabet, setting)
    counts_path = Path(f"{base}.counts.tsv")
    row = {"database": database, "alphabet": alphabet, "k": ALPHABETS[alphabet][0],
           "letters": ALPHABETS[alphabet][1], "pr_same_from": setting or "region"}
    if not counts_path.exists():
        return [row | {"score": score, "status": "not finished"} for score in SCORES]
    counts = pl.read_csv(counts_path, separator="\t").filter(
        (pl.col("counted") == "pairs") & (pl.col("cutoff") == 1))
    hist_path = Path(f"{base}.hits_per_query.tsv")
    have_hist = hist_path.exists() and hist_path.stat().st_size > 0
    rows = []
    for score in SCORES:
        n = counts.filter(pl.col("column") == score)["n"].item()
        if not have_hist:  # the count is final, its spread over queries is not written yet
            rows.append(row | {"score": score, "status": "done, no standard error yet",
                               "n_pairs": n, "chance_hits_per_query": n / N_QUERIES,
                               "standard_error": None})
            continue
        per_query = pl.read_csv(hist_path, separator="\t").filter(pl.col("cutoff") == 1)
        hist = per_query.filter(pl.col("score") == score)
        hits, queries = hist["n_hits"], hist["n_queries_with_that_many"]
        assert queries.sum() == N_QUERIES and (hits * queries).sum() == n, counts_path
        mean = n / N_QUERIES
        variance = ((hits - mean) ** 2 * queries).sum() / (N_QUERIES - 1)
        rows.append(row | {"score": score, "status": "done", "n_pairs": n,
                           "chance_hits_per_query": mean,
                           "standard_error": (variance / N_QUERIES) ** 0.5})
    return rows


def draw(ax, part: pl.DataFrame):
    ax.axhspan(*RULE, color=pf.OKABE_ITO["bluish_green"], alpha=0.18, lw=0,
               label="rule set beforehand: 0.5 to 2")
    ax.axhline(1, color="black", lw=0.5, label="1 = an E-value of 1 means what it says")
    for setting, (name, colour, marker, dx) in SETTINGS.items():
        rows = part.filter(pl.col("pr_same_from") == (setting or "region"))
        xs = [X[a] + dx for a in rows["alphabet"]]
        ax.errorbar(xs, rows["chance_hits_per_query"], yerr=rows["standard_error"].fill_null(0),
                    ls="", marker=marker, ms=3.5, color=colour, elinewidth=0.5,
                    label=name)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 3], ["0.1", "0.2", "0.5", "1", "2", "3"])
    ax.set_yticks([], minor=True)
    ax.set_ylim(0.12, 3.2)
    ax.set_xticks(list(X.values()),
                  [f"{a}\nk={k}" for a, (k, _) in ALPHABETS.items()], fontsize=5)
    ax.tick_params(axis="x", length=2)


def main():
    rows = [r for d in DATABASES for a in ALPHABETS for s in SETTINGS
            for r in one_search(d, a, s)]
    table = pl.DataFrame(rows)
    table.write_csv(TABLE, separator="\t", float_precision=4)
    done = table.filter(pl.col("status") != "not finished")

    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 105, nrows=2, ncols=2, sharex=True, sharey=True)
    for i, (database, db_name) in enumerate(DATABASES.items()):
        for j, (score, score_name) in enumerate(SCORES.items()):
            ax = axs[i, j]
            draw(ax, done.filter((pl.col("database") == database)
                                 & (pl.col("score") == score)))
            ax.set_title(f"{db_name}; {score_name}", loc="left", fontsize=6, pad=2)
            running = table.filter((pl.col("database") == database)
                                   & (pl.col("score") == score)
                                   & (pl.col("status") == "not finished"))
            for alphabet, setting in zip(running["alphabet"], running["pr_same_from"]):
                dx = SETTINGS["" if setting == "region" else setting][3]
                ax.text(X[alphabet] + dx, 0.13, "still running", rotation=90, fontsize=5,
                        ha="center", va="bottom", color="black")
            if j == 0:
                ax.set_ylabel("Chance hits per query\nat a run E-value of 1")
            pf.panel_label(ax, "abcd"[2 * i + j], dy_pt=10)
    fig.supxlabel("Alphabet, grouped by number of letters (2, 4 to 6, 12 to 17, 20)",
                  fontsize=7)
    pf.shared_legend(fig, ncol=2)
    pf.save(fig, str(FIGURE))
    print(table)


if __name__ == "__main__":
    main()
