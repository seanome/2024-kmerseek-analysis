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


@pytest.mark.parametrize("historical", [False, True])
def test_launch_uses_export_configuration(historical):
    command = [
        "make",
        "-n",
        "-f",
        str(PIPELINE / "Makefile"),
        "full",
        "RUN_DIR=/tmp/demo",
        "REFERENCE_TAG=custom",
        "PR_SAME_FROM=region",
        "QUERY_CHUNK_SIZE=3",
    ]
    if historical:
        command += ["KM="]
    output = subprocess.check_output(command, text=True)
    assert "--reference_tag custom" in output
    assert '--pr_same_from "region"' in output
    assert "--query_chunk_size 3" in output
    assert ("785582657" if historical else "f7fc3df48") in output


@pytest.mark.parametrize(
    "case,complete",
    [
        ("missing", False),
        ("partial", False),
        ("duplicate", False),
        ("unfitted", True),
        ("refused", False),
        ("zero", True),
    ],
)
def test_coverage_and_export_guard(tmp_path, case, complete):
    import gzip
    from search_coverage import search_coverage, require_complete

    (tmp_path / "queries.fasta").write_text(">q1\nAAA\n>q2\nAAA\n>q3\nAAA\n")
    st = pl.DataFrame({"alphabet": ["hp"], "ksize": [19]})
    for arm in ("exact", "extend"):
        for chunk in ("chunk001", "chunk002"):
            if case == "missing" or (case == "partial" and chunk == "chunk002"):
                continue
            slug = f"hp.k19.{arm}.{chunk}"
            with gzip.open(tmp_path / (slug + ".transfers.tsv.gz"), "wt") as fh:
                fh.write(
                    "query\n"
                    if case == "refused"
                    else "query\tregion_evalue\tregion_tfidf\n"
                )
            row = f"hp\t19\t{arm}\t{chunk}\t{'no' if case == 'unfitted' else 'yes'}\n"
            (tmp_path / (slug + ".stats.tsv")).write_text(
                "alphabet\tksize\tarm\tchunk\tfitted\n"
                + row * (2 if case == "duplicate" else 1)
            )
    coverage = search_coverage(tmp_path, tmp_path, tmp_path, st, 2)
    assert coverage["expected_chunks"].to_list() == [2, 2]
    assert coverage["expected_queries"].to_list() == [3, 3]
    assert coverage["complete"].to_list() == [complete, complete]
    coverage.write_csv(tmp_path / "setting_coverage.csv")
    pl.DataFrame(
        {"tool": ["MMseqs2", "phmmer", "hmmscan"], "complete": [True, True, True]}
    ).write_csv(tmp_path / "comparator_coverage.csv")
    if complete:
        require_complete(tmp_path, st)
    else:
        with pytest.raises(ValueError, match="Incomplete"):
            require_complete(tmp_path, st)


def test_partial_comparator_blocks_export(tmp_path):
    from search_coverage import comparator_coverage, require_complete

    (tmp_path / "queries.fasta").write_text(">q1\nAAA\n>q2\nAAA\n")
    directories = [
        ("MMseqs2", tmp_path, ".mmseqs2.tsv.gz"),
        ("phmmer", tmp_path, ".phmmer.domtbl.gz"),
        ("hmmscan", tmp_path, ".hmmscan.domtbl.gz"),
    ]
    for _, _, suffix in directories:
        (tmp_path / ("chunk001" + suffix)).touch()
    coverage = comparator_coverage(tmp_path, directories, 1)
    assert not coverage["complete"].any()
    coverage.write_csv(tmp_path / "comparator_coverage.csv")
    with pytest.raises(ValueError, match="Incomplete comparator"):
        require_complete(tmp_path, pl.DataFrame({"alphabet": ["hp"], "ksize": [19]}))


def test_intentional_skips_use_explicit_selection():
    settings = pl.DataFrame({"alphabet": ["hp", "protein20"], "ksize": [19, 5]})
    selected = lb.selected_settings(settings, "protein20:5")
    assert selected.rows() == [("hp", 19)]
    assert lb.expected_settings(selected) == {
        "kmerseek hp k19 exact",
        "kmerseek hp k19 extend",
    }
    with pytest.raises(ValueError, match="Unknown skipped settings"):
        lb.selected_settings(settings, "protein20:6")
    command = [
        "make",
        "-n",
        "-f",
        str(PIPELINE / "Makefile"),
        "leaderboard",
        "RUN_DIR=/tmp/demo",
    ]
    output = subprocess.check_output(command, text=True)
    assert (
        "--skip-settings funcgroups8:7,gbmr4:13,hsdm17:5,polarity4:11,dayhoff6:8"
        in output
    )
    assert output.count("--skip-settings") == 1


def test_extra_partial_setting_excluded_from_results_and_compute(tmp_path):
    settings = pl.DataFrame({"alphabet": ["hp"], "ksize": [19]})
    expected = lb.expected_settings(settings)
    frame = pl.DataFrame(
        {
            "setting": [
                "kmerseek hp k19 exact",
                "kmerseek protein20 k5 exact",
                "MMseqs2",
                "phmmer",
                "hmmscan Pfam 33.1",
            ],
            "value": [1.0, 0.5, 0.0, 0.0, 0.0],
        }
    )
    selected = lb.select_result_settings(frame, expected)
    assert "kmerseek protein20 k5 exact" not in selected["setting"]
    assert selected.height == 4
    trace = tmp_path / "trace.tsv"
    trace.write_text(
        "name\trealtime\tcpus\tpeak_rss\n"
        "kmerseekSearch (hp.k19.exact.chunk001)\t1s\t1\t1 GB\n"
        "kmerseekSearch (protein20.k5.exact.chunk001)\t2s\t1\t1 GB\n"
    )
    rows = lb.compute_rows(trace, None, settings, "sprot", "region")
    assert [r["setting"] for r in rows] == ["hp.k19.exact"]
    assert rows[0]["wall_s"] == 1.0


def test_scorer_cli_fixture_has_matching_fasta(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "score_fixture", PIPELINE / "bin/test_score_transfers.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.build(tmp_path)
    q = pl.read_csv(tmp_path / "inputs/queries.tsv", separator="\t")
    fasta = (tmp_path / "inputs/queries.fasta").read_text().splitlines()
    assert [line[1:] for line in fasta if line.startswith("> ".strip())] == q[
        "query"
    ].to_list()
    assert all(len(line) == 300 for line in fasta if not line.startswith(">"))


@pytest.mark.parametrize("use_skip", [False, True])
def test_exporter_cli_excludes_partial_unselected_setting(tmp_path, use_skip):
    import sys

    spec = importlib.util.spec_from_file_location(
        "cli_fixture", PIPELINE / "bin/test_score_transfers.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.build(tmp_path)
    fixture.run(tmp_path, "full", "--read-test-half")
    scores = tmp_path / "full"
    pl.DataFrame(
        {
            "alphabet": ["hp_pbotc_1st_ed2", "hp_pbotc_1st_ed2", "protein20"],
            "ksize": [19, 19, 5],
            "arm": ["exact", "extend", "exact"],
            "complete": [True, True, False],
        }
    ).write_csv(scores / "setting_coverage.csv")
    summary = pl.read_csv(scores / "setting_summary.csv").select(
        "setting", "cutoff_tune"
    )
    summary = pl.concat(
        [
            summary,
            pl.DataFrame({"setting": ["MMseqs2", "phmmer"], "cutoff_tune": [0.0, 0.0]}),
        ]
    )
    summary.write_csv(scores / "setting_summary.csv")
    settings = tmp_path / "selected.tsv"
    settings.write_text(
        "alphabet\tksize\tc_opt\nhp_pbotc_1st_ed2\t19\t1.59\n"
        + ("protein20\t5\t1.0\n" if use_skip else "")
    )
    args = [
        sys.executable,
        str(PIPELINE / "bin/leaderboard_rows.py"),
        "--scores",
        str(scores),
        "--inputs",
        str(tmp_path / "inputs"),
        "--settings",
        str(settings),
        "--kmerseek-version",
        "0.6.0-rc1",
        "--reference-tag",
        "sprot2019_08",
        "--pr-same-from",
        "region-length-scaled",
        "--commit",
        "test",
        "--half",
        "tune",
        "--out",
        str(tmp_path / "lb"),
    ]
    if use_skip:
        # Extract the actual option name/value through both Make shell layers.
        output = subprocess.check_output(
            [
                "make",
                "-n",
                "-f",
                str(PIPELINE / "Makefile"),
                "leaderboard",
                "RUN_DIR=/tmp/demo",
                "SKIP_SETTINGS=protein20:5",
            ],
            text=True,
        )
        outer = shlex.split(output.replace("\\\n", ""))
        wrap = outer[outer.index("--wrap") + 1]
        inner = shlex.split(wrap)
        index = inner.index("--skip-settings")
        args += inner[index : index + 2]
    subprocess.run(args, check=True, capture_output=True, text=True)
    result = pl.read_csv(tmp_path / "lb/time_split_pfam33_38.tune.results.csv")
    assert not result["setting"].str.contains("protein20").any()
    assert (
        result.filter(pl.col("setting") == "hp_pbotc_1st_ed2.k19.exact")["value"].sum()
        == 0
    )
