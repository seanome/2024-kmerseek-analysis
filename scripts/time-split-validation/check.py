"""Check coverage of the completed pilot and compare a fresh scoring subset."""

import argparse
import json
import sys
from pathlib import Path
import polars as pl

BIN = Path(__file__).resolve().parents[2] / "nextflow-runs/time-split-pfam/bin"
sys.path.insert(0, str(BIN))
from search_coverage import search_coverage, comparator_coverage, require_complete

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["prepare", "check"])
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
r = a.run / "results-pilot-kmerseek0.6"
a.out.mkdir(parents=True, exist_ok=True)
selected = pl.DataFrame(
    {
        "alphabet": ["hp_pbotc_1st_ed2", "hp_pbotc_1st_ed2", "protein20"],
        "ksize": [19, 21, 7],
    }
)
st = pl.read_csv(a.run / "inputs/settings.tsv", separator="\t")
selected = selected.join(st, on=["alphabet", "ksize"], how="left")
assert selected.height == 3 and selected["c_opt"].null_count() == 0
if a.mode == "prepare":
    selected.write_csv(a.out / "settings.tsv", separator="\t")
    skipped = {"funcgroups8:7", "gbmr4:13", "hsdm17:5", "polarity4:11", "dayhoff6:8"}
    kept = st.filter(
        ~pl.concat_str("alphabet", pl.lit(":"), pl.col("ksize").cast(pl.String)).is_in(
            skipped
        )
    )
    cover = search_coverage(
        a.run / "inputs/pilot", r / "kmerseek", r / "kmerseek", kept, 2000
    )
    cover.write_csv(a.out / "setting_coverage.csv")
    comp = comparator_coverage(
        a.run / "inputs/pilot",
        [
            (t, r / d, s)
            for t, d, s in [
                ("MMseqs2", "mmseqs2", ".mmseqs2.tsv.gz"),
                ("phmmer", "phmmer", ".phmmer.domtbl.gz"),
                ("hmmscan", "hmmscan", ".hmmscan.domtbl.gz"),
            ]
        ],
        2000,
    )
    comp.write_csv(a.out / "comparator_coverage.csv")
    require_complete(a.out, kept)
    print(
        json.dumps(
            {
                "settings": kept.height,
                "arms": cover.height,
                "complete_arms": sum(cover["complete"]),
                "expected_queries": cover["expected_queries"].unique().to_list(),
                "unfitted_chunks": sum(cover["unfitted_chunks"]),
                "comparators_complete": comp["complete"].to_list(),
            }
        )
    )
else:
    scores = a.out / "results/scores"
    require_complete(scores, selected)
    coverage = pl.read_csv(
        scores / "setting_coverage.csv", schema_overrides={"ksize": pl.String}
    )
    pairs = selected.select("alphabet", pl.col("ksize").cast(pl.String))
    complete_arms = (
        coverage.join(pairs, on=["alphabet", "ksize"])
        .filter(pl.col("complete") & pl.col("arm").is_in(["exact", "extend"]))
        .height
    )
    old = pl.read_csv(r / "scores/setting_summary.csv")
    new = pl.read_csv(scores / "setting_summary.csv")
    expected = set(new["setting"])
    old = old.filter(pl.col("setting").is_in(expected)).sort("setting")
    new = new.sort("setting")
    from polars.testing import assert_frame_equal

    assert_frame_equal(
        old.select(new.columns), new, check_dtypes=False, rel_tol=1e-8, abs_tol=1e-10
    )
    print(
        json.dumps(
            {
                "matched_summary_rows": new.height,
                "complete_selected_arms": complete_arms,
                "comparison": "fresh scorer versus original pilot summaries",
            }
        )
    )
