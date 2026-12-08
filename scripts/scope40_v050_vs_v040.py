"""SCOPe40: does kmerseek 0.5.0 score differently from 0.4.0, search by search?

Joins the per-search score tables of the 0.5.0 run (PR 229) to the 0.4.0 table (PR 107) on
alphabet, k and setting, and compares `auc_ref_db`: per query, the share of true relatives
ranked above the first different-fold hit, out of every relative in the database, averaged
over the 5,713 queries. Extension searches are ranked by `region_evalue`, exact searches by
`jaccard`, as in the Results section (PR 228).

The run may still be going: the table says how many searches it holds, and every count in
the figure is a count of finished searches.

Inputs
  --new   folder of <alphabet>.k<k>.<setting>.auc.tsv and .fit.txt copied from Sherlock
          /scratch/users/olgabot/scope/results-scope40-alphabet-ksize-v050/scores
          (default ~/data/scope/results-scope40-alphabet-ksize-v050-scores-2026-12-08,
          copied 2026-12-08 after the run ended, all 1,696 searches)
  --old   ~/data/scope/results-scope40-alphabet-ksize-v040-full-identity/scope40_v040_auc.tsv

Outputs
  tables/scope40_v050_vs_v040_per_search.tsv   one row per finished 0.5.0 search and level
  figures/scope40_v050_vs_v040_per_search.{pdf,svg,png}

  --collect   read the inputs and rewrite the table; without it, redraw from the table.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
NEW = Path.home() / "data/scope/results-scope40-alphabet-ksize-v050-scores-2026-12-08"
OLD = Path.home() / "data/scope/results-scope40-alphabet-ksize-v040-full-identity/scope40_v040_auc.tsv"
TABLE = REPO / "tables/scope40_v050_vs_v040_per_search.tsv"
FIGURE = REPO / "figures/scope40_v050_vs_v040_per_search"
KEY = ["alphabet", "ksize", "setting"]
LEVELS = ["family", "superfamily"]
N_SEARCHES_PLANNED = 1696


def ranked(d):
    """The score each search is ranked by: region_evalue, or jaccard for an exact search."""
    return d.filter(
        ((pl.col("setting") != "exact") & (pl.col("score") == "region_evalue"))
        | ((pl.col("setting") == "exact") & (pl.col("score") == "jaccard"))
    )


def fit_state(path):
    text = path.read_text()
    if "no fit (" in text:
        return "no fit, ranked by run E-value"
    if "stored in the index" in text or "fitted now" in text:
        return "fit stored in the index"
    return "exact search, no fit needed"


def collect(new_dir, old_path):
    files = sorted(new_dir.glob("*.auc.tsv"))
    cols = KEY + ["score", "status", "n_rows", "level", "n_ref_with_hits", "auc_ref_db"]
    types = {"ksize": pl.Int64, "auc_ref_db": pl.Float64, "n_rows": pl.Int64, "n_ref_with_hits": pl.Int64}
    new = pl.concat(
        [pl.read_csv(f, separator="\t", infer_schema_length=None, schema_overrides=types).select(cols)
         for f in files], how="vertical_relaxed")
    assert new.select(KEY).unique().height == len(files), "one search per file expected"
    fits = pl.DataFrame(
        [dict(zip(KEY + ["fit_v050"], (*f.name.removesuffix(".auc.tsv").split(".", 2), None))) for f in files]
    ).with_columns(
        ksize=pl.col("ksize").str.strip_prefix("k").cast(pl.Int64),
        fit_v050=pl.Series([fit_state(f.with_name(f.name.replace(".auc.tsv", ".fit.txt"))) for f in files]),
    )
    old = pl.read_csv(old_path, separator="\t", infer_schema_length=200_000)
    old_state = old.group_by(KEY).agg(refused=(pl.col("status") == "nofit").any()).select(
        KEY + [pl.when("refused").then(pl.lit("refused: no fit")).otherwise(pl.lit("scored")).alias("v040")])
    old_scores = ranked(old).filter(pl.col("status") == "ok").select(
        KEY + ["level", pl.col("auc_ref_db").alias("auc_v040"), pl.col("n_rows").alias("n_rows_v040"),
               pl.col("n_ref_with_hits").alias("n_queries_with_hits_v040")])
    out = (
        ranked(new).filter(pl.col("level").is_in(LEVELS))
        .rename({"auc_ref_db": "auc_v050", "n_rows": "n_rows_v050",
                 "n_ref_with_hits": "n_queries_with_hits_v050", "status": "status_v050"})
        .join(fits, on=KEY, how="left", validate="m:1")
        .join(old_state, on=KEY, how="left", validate="m:1")
        .join(old_scores, on=KEY + ["level"], how="left", validate="1:1")
        .with_columns(
            v040=pl.col("v040").fill_null("not run: alphabet new in 0.5.0"),
            difference=pl.col("auc_v050") - pl.col("auc_v040"),
        )
        .select(KEY + ["level", "fit_v050", "v040", "status_v050", "auc_v040", "auc_v050", "difference",
                       "n_rows_v040", "n_rows_v050", "n_queries_with_hits_v040", "n_queries_with_hits_v050"])
        .sort(KEY + ["level"])
    )
    assert out.height == 2 * len(files), (out.height, len(files))
    assert out["fit_v050"].null_count() == 0
    # fit_state gives the exact label to any fit file it does not recognise (the pipeline
    # writes "not reported"), so only an exact search may carry it
    mislabelled = out.filter((pl.col("fit_v050") == "exact search, no fit needed") != (pl.col("setting") == "exact"))
    assert mislabelled.height == 0, mislabelled.select(KEY + ["fit_v050"]).unique()
    # a search 0.4.0 scored must have its 0.4.0 value
    assert out.filter((pl.col("v040") == "scored") & pl.col("auc_v040").is_null()).height == 0
    TABLE.parent.mkdir(exist_ok=True)
    out.write_csv(TABLE, separator="\t", float_precision=6)
    print(f"wrote {TABLE} ({out.height} rows, {len(files)} searches)")


def summarise(t):
    fam = t.filter(pl.col("level") == "family")
    print(f"finished 0.5.0 searches: {fam.height} of {N_SEARCHES_PLANNED}")
    print(fam.group_by("v040").agg(n=pl.len()).sort("v040"))
    for level in LEVELS:
        both = t.filter((pl.col("level") == level) & pl.col("auc_v040").is_not_null())
        print(f"\n{level}: {both.height} searches scored by both versions")
        print(both.group_by("fit_v050").agg(
            n=pl.len(),
            changed_over_0_001=(pl.col("difference").abs() > 0.001).sum(),
            changed_over_0_01=(pl.col("difference").abs() > 0.01).sum(),
            higher_in_v050=(pl.col("difference") > 0.001).sum(),
            lower_in_v050=(pl.col("difference") < -0.001).sum(),
            median_difference=pl.col("difference").median().round(4),
            largest_drop=pl.col("difference").min().round(4),
            largest_gain=pl.col("difference").max().round(4),
        ).sort("fit_v050"))
    with pl.Config(tbl_rows=12, tbl_cols=12, tbl_width_chars=200):
        show = KEY + ["fit_v050", "v040", "auc_v040", "auc_v050", "difference"]
        print("\nfamily, best 0.5.0 searches")
        print(fam.sort("auc_v050", descending=True).select(show).head(8))
        print("family, largest drops")
        print(fam.sort("difference", nulls_last=True).select(show).head(6))
        print("family, largest gains")
        print(fam.sort("difference", descending=True, nulls_last=True).select(show).head(6))
        print("family, searches 0.4.0 refused, best in 0.5.0")
        print(fam.filter(pl.col("v040") == "refused: no fit").sort("auc_v050", descending=True).select(show).head(6))


def draw(t):
    sys.path.insert(0, str(REPO / "notebooks"))
    import pubfig as pf
    pf.use_style()
    fam = t.filter((pl.col("level") == "family") & pl.col("auc_v040").is_not_null())
    styles = [  # fit state, colour, marker
        ("exact search, no fit needed", pf.GREY, "s"),
        ("fit stored in the index", pf.OKABE_ITO["blue"], "o"),
        ("no fit, ranked by run E-value", pf.OKABE_ITO["vermillion"], "^"),
    ]
    fig, (ax, bx) = pf.figure(pf.TWO_COLUMN_MM, 75, ncols=2)
    top = 1.08 * max(fam["auc_v040"].max(), fam["auc_v050"].max())
    ax.plot([0, top], [0, top], color="black", linewidth=0.5, label="same score in both versions")
    for state, colour, marker in styles:
        d = fam.filter(pl.col("fit_v050") == state)
        kw = dict(linestyle="none", marker=marker, color=colour, markersize=2.5, markeredgewidth=0, alpha=0.8)
        ax.plot(d["auc_v040"], d["auc_v050"], label=f"0.5.0: {state} (n = {d.height})", **kw)
        bx.plot(d["auc_v040"], d["difference"], **kw)
    for alphabet, ksize, setting, words, offset, ha in [
        ("protein20", 4, "c_max", "protein20, k = 4,\nC = c_max", (0, 5), "center"),
        ("sdm12", 5, "c_opt", "sdm12, k = 5,\nC = c_opt", (-5, 0), "right"),
    ]:
        r = fam.filter((pl.col("alphabet") == alphabet) & (pl.col("ksize") == ksize) & (pl.col("setting") == setting))
        if r.height:
            ax.annotate(words, (r["auc_v040"][0], r["auc_v050"][0]), xytext=offset, textcoords="offset points",
                        ha=ha, va="bottom" if offset[1] else "center", fontsize=5)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.set_xlabel("kmerseek 0.4.0: same-family score")
    ax.set_ylabel("kmerseek 0.5.0: same-family score")
    bx.axhline(0, color="black", linewidth=0.5)
    for y in (-0.01, 0.01):
        bx.axhline(y, color="black", linewidth=0.5, linestyle="--",
                   label="change of 0.01, the bar for rewriting the Results" if y > 0 else None)
    bx.set_xlim(0, top)
    bx.set_xlabel("kmerseek 0.4.0: same-family score")
    bx.set_ylabel("0.5.0 minus 0.4.0 (same-family score)")
    pf.shared_legend(fig, ncol=2)
    for a, letter in zip((ax, bx), "ab"):
        pf.panel_label(a, letter)
    pf.save(fig, FIGURE)
    print(f"drew {fam.height} searches; wrote {FIGURE}.pdf .svg .png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--new", type=Path, default=NEW)
    p.add_argument("--old", type=Path, default=OLD)
    args = p.parse_args()
    if args.collect:
        collect(args.new, args.old)
    table = pl.read_csv(TABLE, separator="\t", infer_schema_length=None)
    summarise(table)
    draw(table)
