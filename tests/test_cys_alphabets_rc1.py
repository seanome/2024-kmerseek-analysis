"""Check inclusive user ranges and grouped execution without running kmerseek."""

import csv
import importlib.util
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_cys_alphabets_rc1 as prep


def test_manifest_matches_all_requested_ranges():
    rows = list(
        csv.DictReader(
            (ROOT / "tables/cys_frameworks/settings_ten_alphabets_rc1.csv").open()
        )
    )
    expected = [
        (17, 39),
        (15, 30),
        (15, 31),
        (15, 29),
        (17, 30),
        (15, 31),
        (16, 36),
        (16, 39),
        (8, 17),
        (8, 18),
    ]
    assert len(rows) == 168
    assert len({(r["alphabet"], r["ksize"]) for r in rows}) == 168
    assert len({r["alphabet"] for r in rows}) == 10
    for alphabet, (lo, hi) in zip(prep.RANGES, expected):
        assert {int(r["ksize"]) for r in rows if r["alphabet"] == alphabet} == set(
            range(lo, hi + 1)
        )
    assert all(r["moltype"] == r["alphabet"] and r["mask"] == "false" for r in rows)


def test_grouping_preserves_every_setting_and_bounds_requests(tmp_path, monkeypatch):
    predictions = [
        dict(alphabet=a, ksize=k, memory_gb=60, hours=6)
        for a, (lo, hi) in prep.RANGES.items()
        for k in range(lo, hi + 1)
    ]
    monkeypatch.setattr(prep, "predict", lambda history: (predictions, []))
    rows, resources = prep.prepare(tmp_path, tmp_path / "out")
    assert len(rows) == 168
    assert sum(1 for r in rows for c in prep.CLADES) == 504
    for a in prep.RANGES:
        for b in {r["batch"] for r in rows if r["alphabet"] == a}:
            n = sum(r["alphabet"] == a and r["batch"] == b for r in rows)
            assert n <= 3
            for c in prep.CLADES:
                assert resources["phylum=%s %s batch%s" % (c, a, b)]["hours"] == 6 * n
    assert "alphabet_batches = true" in (tmp_path / "out/restart.config").read_text()
    assert "executor.queueSize = 20" in (tmp_path / "out/restart.config").read_text()
    with pytest.raises(FileExistsError):
        prep.prepare(tmp_path, tmp_path / "out")


def test_unresolved_pilot_failure_blocks_launch(tmp_path):
    d = tmp_path / "pilot-alphabets"
    d.mkdir()
    (d / "failure.trace.txt").write_text(
        "process\ttag\tstatus\texit\nsearchQueries\tphylum=Cnidaria gbmr4 k8\tFAILED\t137\n"
    )
    with pytest.raises(ValueError, match="Unresolved"):
        prep.predict(tmp_path)
