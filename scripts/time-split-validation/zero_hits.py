#!/usr/bin/env python3
"""Run four zero-hit scorer/chooser/export checks without pytest.

Usage: python3 zero_hit_sherlock.py /path/to/2024-kmerseek-analysis
Uses only synthetic inputs in a temporary directory. No search tool runs.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl


def check_case(pipeline, fixture, folder, half, empty_hmmscan):
    folder.mkdir()
    fixture.build(folder)
    for alphabet, k in [("hp_pbotc_1st_ed2", 19), ("protein20", 5)]:
        for arm in ["exact", "extend"]:
            slug = f"{alphabet}.k{k}.{arm}.chunk001"
            fixture.write_gz(
                folder / "kmerseek" / (slug + ".transfers.tsv.gz"), fixture.KM_HEADER
            )
            (folder / "stats" / (slug + ".stats.tsv")).write_text(
                "alphabet\tksize\tarm\tchunk\tfitted\n"
                f"{alphabet}\t{k}\t{arm}\tchunk001\tyes\n"
            )
    if empty_hmmscan:
        fixture.write_gz(folder / "hmmscan/chunk001.hmmscan.domtbl.gz", "")

    result = fixture.run(
        folder, "scores", *(["--read-test-half"] if half == "test" else [])
    )
    scores = folder / "scores"
    coverage = pl.read_csv(scores / "setting_coverage.csv")
    assert coverage.height == 4 and coverage["complete"].all(), coverage
    assert pl.read_csv(scores / "comparator_coverage.csv")["complete"].all()
    summary = pl.read_csv(scores / "setting_summary.csv")
    km = summary.filter(pl.col("setting").str.starts_with("kmerseek "))
    assert km.height == 4, km
    assert km["cutoff_tune"].to_list() == [float("-inf")] * 4, km
    assert km["n_calls"].sum() == 0, km
    assert result["kmerseek_settings"] == 4, result
    assert result["tune_unique_finds"] == 0, result
    assert result["tune_expected"] == 0, result
    if half == "test":
        assert km["found_test"].sum() == 0, km
        assert km["decoy_rate_test"].sum() == 0, km
        assert result["test_unique_finds"] == 0, result
        assert result["test_decoy_rate"] == 0, result
        assert result["p4_holds"] is False, result
    else:
        subprocess.run(
            [
                sys.executable,
                str(pipeline / "bin/choose_leaderboard_settings.py"),
                "--scores",
                str(scores),
                "--inputs",
                str(folder / "inputs"),
                "--settings",
                str(folder / "inputs/settings.tsv"),
                "--out",
                str(folder / "chosen"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        chosen = pl.read_csv(folder / "chosen/leaderboard_settings.tsv", separator="\t")
        assert set(chosen["alphabet"]) == {"hp_pbotc_1st_ed2", "protein20"}, chosen

    subprocess.run(
        [
            sys.executable,
            str(pipeline / "bin/leaderboard_rows.py"),
            "--scores",
            str(scores),
            "--inputs",
            str(folder / "inputs"),
            "--settings",
            str(folder / "inputs/settings.tsv"),
            "--kmerseek-version",
            "0.6.0-rc1",
            "--reference-tag",
            "sprot2019_08",
            "--pr-same-from",
            "region-length-scaled",
            "--commit",
            "synthetic-zero-hit-check",
            "--half",
            half,
            "--out",
            str(folder / "lb"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exported = pl.read_csv(folder / f"lb/time_split_pfam33_38.{half}.results.csv")
    km_rows = exported.filter(pl.col("tool") == "kmerseek")
    assert km_rows["setting"].n_unique() == 4, km_rows
    assert km_rows["value"].sum() == 0, km_rows
    check = {
        "half": half,
        "empty_hmmscan": empty_hmmscan,
        "complete_kmerseek_arms": coverage.height,
        "summary_kmerseek_arms": km.height,
        "exported_kmerseek_arms": km_rows["setting"].n_unique(),
        "exported_kmerseek_rows": km_rows.height,
        "chooser_checked": half == "tune",
        "passed": True,
    }
    print(json.dumps(check, sort_keys=True), flush=True)
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    pipeline = args.repo.resolve() / "nextflow-runs/time-split-pfam"
    spec = importlib.util.spec_from_file_location(
        "zero_fixture", pipeline / "bin/test_score_transfers.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    with tempfile.TemporaryDirectory(prefix="time-split-zero-hit-") as temporary:
        cases = [
            check_case(
                pipeline,
                fixture,
                Path(temporary) / f"{half}-hmmscan-empty-{empty_hmmscan}",
                half,
                empty_hmmscan,
            )
            for half in ["tune", "test"]
            for empty_hmmscan in [False, True]
        ]
    assert len(cases) == 4
    print(
        "PASS: four zero-hit cases; real scorer, tune chooser, and exporter", flush=True
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        for name in ("stdout", "stderr"):
            output = getattr(error, name, None)
            if output:
                print(
                    output.decode() if isinstance(output, bytes) else output,
                    file=sys.stderr,
                )
        raise
