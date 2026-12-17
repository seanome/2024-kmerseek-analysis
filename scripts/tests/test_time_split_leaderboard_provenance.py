"""Keep result labels and index costs tied to the requested run."""

import importlib.util
import shlex
import subprocess
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "nextflow-runs/time-split-pfam"
spec = importlib.util.spec_from_file_location(
    "time_split_leaderboard", PIPELINE / "bin/leaderboard_rows.py"
)
lb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lb)


@pytest.mark.parametrize("version", ["0.4.0-rc5", "0.6.0-rc1"])
def test_version_is_explicit(version):
    assert lb.tool_of("kmerseek hp k19 exact", version)["tool_version"] == version


def test_index_cost_uses_exact_reference_and_rule(tmp_path):
    trace = tmp_path / "trace.tsv"
    trace.write_text("name\trealtime\tcpus\tpeak_rss\n")
    for reference, rule, seconds in [
        ("sprot", "", 1),
        ("sprot", ".pr-same-from-region", 2),
        ("seed", ".pr-same-from-region-length-scaled", 3),
        ("sprot", ".pr-same-from-region-length-scaled", 40),
    ]:
        folder = tmp_path / f"{reference}.hp.k19{rule}.kmerseek.rocksdb"
        folder.mkdir()
        (folder / "index.log").write_text(
            f"2026-01-01T00:00:00 start\n2026-01-01T00:00:{seconds:02d} end\n"
        )
    settings = pl.DataFrame({"alphabet": ["hp"], "ksize": [19]})
    rows = lb.compute_rows(trace, tmp_path, settings, "sprot", "region-length-scaled")
    assert [row["wall_s"] for row in rows] == [40, 40]
    assert [
        row["wall_s"] for row in lb.compute_rows(trace, tmp_path, settings, "sprot", "")
    ] == [1, 1]
    with pytest.raises(FileNotFoundError):
        lb.compute_rows(trace, tmp_path, settings, "absent", "region-length-scaled")


@pytest.mark.parametrize("historical", [False, True])
def test_make_preserves_provenance_through_wrap(historical):
    command = [
        "make",
        "-n",
        "-f",
        str(PIPELINE / "Makefile"),
        "leaderboard",
        "RUN_DIR=/tmp/time-split",
    ]
    if historical:
        command.append("KM=")
    result = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    # Parse both shell layers; in particular the legacy empty rule must remain an argument.
    outer = shlex.split(result.replace("\\\n", ""))
    wraps = [outer[i + 1] for i, word in enumerate(outer) if word == "--wrap"]
    assert len(wraps) == 2
    for wrap in wraps:
        args = shlex.split(wrap)
        assert args[args.index("--kmerseek-version") + 1] == (
            "0.4.0-rc5" if historical else "0.6.0-rc1"
        )
        assert args[args.index("--pr-same-from") + 1] == (
            "" if historical else "region-length-scaled"
        )


@pytest.mark.parametrize("historical", [False, True])
def test_full_run_and_leaderboard_share_versioned_trace(historical):
    command = [
        "make",
        "-n",
        "-f",
        str(PIPELINE / "Makefile"),
        "RUN_DIR=/tmp/time-split",
    ]
    suffix = "" if historical else "-kmerseek0.6"
    if historical:
        command.append("KM=")
    full = subprocess.run(
        command + ["full"], check=True, capture_output=True, text=True
    ).stdout
    leaderboard = subprocess.run(
        command + ["leaderboard"], check=True, capture_output=True, text=True
    ).stdout
    launch = f"/tmp/time-split/launch-full{suffix}"
    assert f"cd {launch} &&" in full
    assert f"HEAD_SESSION=nf280full{suffix} " in full
    assert f"HEAD_JOBNAME=nfdrv-280-full{suffix} " in full
    assert f"--trace {launch}/trace.full.txt " in leaderboard
