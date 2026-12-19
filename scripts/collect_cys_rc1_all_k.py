#!/usr/bin/env python3
"""Combine batch summaries and check every requested setting against per-query values."""

import argparse
import json
from pathlib import Path
import polars as pl
from polars.testing import assert_frame_equal

KEYS = ["alphabet", "ksize", "clade"]
CLADES = ["Arthropoda", "Cnidaria", "Mollusca"]


def collect(source, settings_path, midpoint, out):
    paths = sorted(source.glob("summary_*/swissprot_all_k_summary.csv"))
    if len(paths) != 24:
        raise ValueError(f"Expected 24 completed batches, found {len(paths)}")
    summary = pl.concat([pl.read_csv(p) for p in paths]).sort(KEYS + ["evalue"])
    per_query = pl.concat(
        [
            pl.read_parquet(p.with_name("swissprot_all_k_per_query.parquet"))
            for p in paths
        ]
    )
    settings = pl.read_csv(settings_path).select("alphabet", "ksize").unique()
    expected = settings.join(pl.DataFrame({"clade": CLADES}), how="cross")
    expected = pl.concat(
        [
            expected,
            pl.DataFrame(
                {"alphabet": ["phmmer"] * 3, "ksize": [0] * 3, "clade": CLADES}
            ),
        ]
    )
    assert_frame_equal(summary.select(KEYS).unique().sort(KEYS), expected.sort(KEYS))
    assert summary.height == 1521
    assert summary.unique(KEYS + ["evalue"]).height == summary.height
    assert per_query.height == 5121 * 169
    assert per_query.unique(KEYS + ["query_id"]).height == per_query.height
    for threshold in [0.01, 1.0, 10.0]:
        checks = per_query.group_by(KEYS).agg(
            pl.len().alias("n_queries"),
            (pl.col("peptide_length") >= pl.col("ksize"))
            .sum()
            .alias("n_length_eligible"),
            *[
                (pl.col(col) <= threshold).fill_null(False).sum().alias(name)
                for col, name in [
                    ("best_e", "n_any_hit"),
                    ("toxin_e", "n_toxin_hit"),
                    ("other_e", "n_other_hit"),
                ]
            ],
            pl.col("n_regions").is_not_null().sum().alias("n_with_rows"),
            (pl.col("n_finite") > 0).fill_null(False).sum().alias("n_with_finite"),
        )
        actual = summary.filter(pl.col("evalue") == threshold).drop("evalue")
        assert_frame_equal(
            actual.sort(KEYS),
            checks.select(actual.columns).sort(KEYS),
            check_dtypes=False,
        )
    old = pl.read_csv(midpoint)
    comparable = summary.join(
        old.select(KEYS + ["evalue"]), on=KEYS + ["evalue"], how="inner"
    )
    assert_frame_equal(
        comparable.sort(KEYS + ["evalue"]),
        old.sort(KEYS + ["evalue"]),
        check_dtypes=False,
    )
    provenance = [json.loads(p.with_name("provenance.json").read_text()) for p in paths]
    assert all(not p["missing"] for p in provenance)
    inputs = [i for p in provenance for i in p["inputs"]]
    assert len(inputs) == len({i["file"] for i in inputs}) == 507
    assert len({p["queries_sha256"] for p in provenance}) == 1
    out.mkdir(parents=True, exist_ok=True)
    summary.write_csv(out / "swissprot_all_k_summary.csv")
    per_query.write_parquet(out / "swissprot_all_k_per_query.parquet")
    (out / "provenance.json").write_text(
        json.dumps({"batches": provenance}, indent=2) + "\n"
    )
    print(
        f"Passed: {summary.height} summary rows; {per_query.height} per-query rows; 507 inputs; all 99 midpoint rows agree."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "settings", "midpoint", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    collect(a.source, a.settings, a.midpoint, a.out)
