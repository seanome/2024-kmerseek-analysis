"""Tests for evalue_source_counts in notebooks/deep_twilight_utils.py.

kmerseek 0.5.x labels a region with no Karlin-Altschul E-value `run`; 0.6.0
(seanome/kmerseek PR 176) labels it `run_step`. Notebook 252's panel b counted only `run`,
so on 0.6.0 output its run bar would read 0. The fixture has 5 calls from each version:
0.5.x has 2 ka + 3 run, 0.6.0 has 1 ka + 1 ka_chain + 4 run_step."""

import sys
from pathlib import Path

import polars as pl
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "notebooks"))

from deep_twilight_utils import evalue_source_counts  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "kmerseek_evalue_sources.csv"


def calls(version: str | None = None) -> pl.DataFrame:
    d = pl.read_csv(FIXTURE)
    return d if version is None else d.filter(pl.col("kmerseek_version") == version)


def test_kmerseek_0_5_counts_run():
    assert evalue_source_counts(calls("0.5.x")) == (2, 3, "run length")


def test_kmerseek_0_6_counts_run_step_and_ka_chain():
    assert evalue_source_counts(calls("0.6.0")) == (2, 4, "run length\nx step factor")


def test_both_versions_together_count_both_labels():
    assert evalue_source_counts(calls()) == (
        4,
        7,
        "run length\n+ run length\nx step factor",
    )


def test_unknown_source_raises():
    d = pl.DataFrame({"evalue_source": ["ka", "poisson"]})
    with pytest.raises(ValueError, match="poisson"):
        evalue_source_counts(d)
