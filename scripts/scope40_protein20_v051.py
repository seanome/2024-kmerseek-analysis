"""SCOPe40, protein20 only: kmerseek 0.5.1 next to 0.4.0 and 0.5.0, search by search.

0.5.0 did not extend protein20 regions past their exact k-mer run (kmerseek PR 171), so its
protein20 searches with a mismatch penalty were exact searches ranked by the run E-value.
0.5.1 holds the fix, and `make run-v051-protein20-sbatch` ran the 30 protein20 searches again
(k = 4 to 8, six settings). This script puts the three versions side by side.

The score is `auc_ref_db`, as in scope40_v050_vs_v040.py: per query, the share of true
relatives ranked above the first different-fold hit, out of every relative in the database,
averaged over the 5,713 queries. Searches with a penalty are ranked by `region_evalue`,
exact searches by `jaccard`.

Inputs
  --new   folder of protein20.k<k>.<setting>.auc.tsv and .fit.txt copied from Sherlock
          /scratch/users/olgabot/scope/results-scope40-alphabet-ksize-v051-protein20/scores
  tables/scope40_v050_vs_v040_per_search.tsv   the 0.4.0 and 0.5.0 values

Outputs
  tables/scope40_protein20_v040_v050_v051.tsv   one row per search and level
  figures/scope40_protein20_v040_v050_v051.{pdf,svg,png}
"""
import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope40_v050_vs_v040 import KEY, LEVELS, REPO, TABLE as BOTH_TABLE, fit_state, ranked  # noqa: E402

NEW = Path.home() / "data/scope/results-scope40-alphabet-ksize-v051-protein20-scores"
TABLE = REPO / "tables/scope40_protein20_v040_v050_v051.tsv"
FIGURE = REPO / "figures/scope40_protein20_v040_v050_v051"
# least to most strict; the penalty C of each is in assets/settings_per_alphabet.tsv
SETTINGS = ["exact", "c_min", "c_min_x1.1", "c_opt", "c_max", "c2"]
SETTING_WORDS = {"exact": "exact", "c_min": "C 0.064", "c_min_x1.1": "C 0.070", "c_opt": "C 0.142",
                 "c_max": "C 0.211", "c2": "C 2"}
N_EXPECTED = 30


def collect(new_dir):
    files = sorted(new_dir.glob("protein20.*.auc.tsv"))
    assert len(files) == N_EXPECTED, f"{len(files)} score files in {new_dir}, expected {N_EXPECTED}"
    types = {"ksize": pl.Int64, "auc_ref_db": pl.Float64}
    new = pl.concat(
        [pl.read_csv(f, separator="\t", infer_schema_length=None, schema_overrides=types)
         .select(KEY + ["score", "status", "level", "auc_ref_db"]) for f in files], how="vertical_relaxed")
    fits = pl.DataFrame({
        "alphabet": ["protein20"] * len(files),
        "ksize": [int(f.name.split(".")[1].removeprefix("k")) for f in files],
        "setting": [f.name.removesuffix(".auc.tsv").split(".", 2)[2] for f in files],
        "fit_v051": [fit_state(f.with_name(f.name.replace(".auc.tsv", ".fit.txt"))) for f in files],
    })
    both = pl.read_csv(BOTH_TABLE, separator="\t", infer_schema_length=None).filter(pl.col("alphabet") == "protein20")
    out = (
        ranked(new).filter(pl.col("level").is_in(LEVELS)).rename({"auc_ref_db": "auc_v051", "status": "status_v051"})
        .join(fits, on=KEY, how="left", validate="m:1")
        .join(both.select(KEY + ["level", "v040", "fit_v050", "auc_v040", "auc_v050"]), on=KEY + ["level"],
              how="left", validate="1:1")
        .with_columns(v051_minus_v040=pl.col("auc_v051") - pl.col("auc_v040"),
                      v051_minus_v050=pl.col("auc_v051") - pl.col("auc_v050"))
        .select(KEY + ["level", "v040", "fit_v050", "fit_v051", "status_v051", "auc_v040", "auc_v050", "auc_v051",
                       "v051_minus_v040", "v051_minus_v050"])
        .sort(["ksize", pl.col("setting").replace_strict({s: i for i, s in enumerate(SETTINGS)}), "level"])
    )
    assert out.height == 2 * N_EXPECTED, out.height
    assert out["auc_v050"].null_count() == 0 and out["fit_v051"].null_count() == 0
    mislabelled = out.filter((pl.col("fit_v051") == "exact search, no fit needed") != (pl.col("setting") == "exact"))
    assert mislabelled.height == 0, mislabelled
    out.write_csv(TABLE, separator="\t", float_precision=6)
    print(f"wrote {TABLE} ({out.height} rows)")


def summarise(t):
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=220):
        for level in LEVELS:
            print(level)
            print(t.filter(pl.col("level") == level).select(
                "ksize", "setting", "v040", "fit_v051", "auc_v040", "auc_v050", "auc_v051", "v051_minus_v040"))
    fam = t.filter(pl.col("level") == "family")
    print(fam.group_by("fit_v051").agg(n=pl.len()).sort("fit_v051"))
    ex = fam.filter(pl.col("setting") == "exact")
    print("exact searches, largest |0.5.1 - 0.5.0|:", ex["v051_minus_v050"].abs().max())


def draw(t):
    sys.path.insert(0, str(REPO / "notebooks"))
    import pubfig as pf
    pf.use_style()
    fam = t.filter(pl.col("level") == "family")
    ks = sorted(fam["ksize"].unique())
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 60, ncols=len(ks), sharey=True)
    versions = [  # column, label, colour, marker, x offset
        ("auc_v040", "kmerseek 0.4.0", pf.GREY, "s", -0.22),
        ("auc_v050", "kmerseek 0.5.0 (regions not extended)", pf.OKABE_ITO["vermillion"], "^", 0.0),
        ("auc_v051", "kmerseek 0.5.1", pf.OKABE_ITO["blue"], "o", 0.22),
    ]
    for ax, k in zip(axs, ks):
        d = fam.filter(pl.col("ksize") == k)
        d = d.with_columns(x=pl.col("setting").replace_strict({s: i for i, s in enumerate(SETTINGS)}))
        for col, label, colour, marker, dx in versions:
            e = d.filter(pl.col(col).is_not_null())
            ax.plot(e["x"] + dx, e[col], linestyle="none", marker=marker, color=colour, markersize=3,
                    markeredgewidth=0, label=label)
        refused = d.filter(pl.col("auc_v040").is_null())
        ax.plot(refused["x"] - 0.22, [0.004] * refused.height, linestyle="none", marker="x", color=pf.GREY,
                markersize=2.5, markeredgewidth=0.5, label="0.4.0 gave no result (no E-value fit)")
        ax.set_xticks(range(len(SETTINGS)), [SETTING_WORDS[s] for s in SETTINGS], rotation=90)
        ax.set_xlim(-0.6, len(SETTINGS) - 0.4)
        ax.set_ylim(0, None)
        for x in range(len(SETTINGS)):
            ax.axvline(x, color="#dddddd", linewidth=0.3, zorder=0)
        ax.set_xlabel(f"k = {k}")
    axs[0].set_ylabel("protein20 same-family score")
    fig.supxlabel("search setting: exact, or mismatch penalty C", fontsize=7)
    pf.shared_legend(fig, ncol=2)
    for a, letter in zip(axs, "abcde"):
        pf.panel_label(a, letter)
    pf.save(fig, FIGURE)
    print(f"wrote {FIGURE}.pdf .svg .png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--new", type=Path, default=NEW)
    args = p.parse_args()
    if args.collect:
        collect(args.new)
    table = pl.read_csv(TABLE, separator="\t", infer_schema_length=None)
    summarise(table)
    draw(table)
