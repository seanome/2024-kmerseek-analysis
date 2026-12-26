"""Keep result labels and index costs tied to the requested run."""

import importlib.util
import re
import shlex
import subprocess
import sys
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


@pytest.mark.parametrize("version", ["0.4.0-rc5", "0.6.0-rc1", "0.6.1"])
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
            "0.4.0-rc5" if historical else "0.6.1"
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
    suffix = "" if historical else "-kmerseek0.6.1"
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
    measured = f"{launch}/pilot_search_measured.csv"
    assert f"/tmp/time-split/launch-pilot{suffix}/trace.pilot.txt {measured}" in full
    assert f"--pilot_measured {measured}" in full


def test_full_resources_are_regenerated_from_selected_pilot(tmp_path):
    pilot = tmp_path / "launch-pilot-kmerseek0.6.1"
    pilot.mkdir()
    trace = pilot / "trace.pilot.txt"
    trace.write_text(
        "name\tstatus\texit\tpeak_rss\trealtime\n"
        "kmerseekSearch (hp_pbotc_1st_ed2.k19.extend.chunk001)\tCOMPLETED\t0\t70 GB\t50m\n"
    )
    command = [
        "make",
        "-f",
        str(PIPELINE / "Makefile"),
        f"RUN_DIR={tmp_path}",
        f"PY={sys.executable}",
    ]
    subprocess.run(
        command + ["measure-full-resources"], check=True, capture_output=True
    )
    measured = tmp_path / "launch-full-kmerseek0.6.1/pilot_search_measured.csv"
    result = pl.read_csv(measured)
    assert result.select("peak_rss_gb", "realtime_min", "queries").rows() == [
        (70.0, 50.0, 440)
    ]
    launch = subprocess.check_output(command + ["-n", "full"], text=True)
    assert f"--pilot_measured {measured}" in launch
    assert trace.read_text().endswith("70 GB\t50m\n")
    trace.unlink()
    failed = subprocess.run(
        command + ["measure-full-resources"], capture_output=True, text=True
    )
    assert failed.returncode != 0
    assert "Missing pilot resource trace:" in failed.stdout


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
    assert '--pr_same_from="region"' in output
    assert "--query_chunk_size 3" in output
    assert ("785582657" if historical else "84bdc40b2") in output


def test_each_kmerseek_version_has_its_own_index_cache():
    """storeDir returns any index whose name it holds, and names omit the version."""

    def cache(km):
        command = ["make", "-n", "-f", str(PIPELINE / "Makefile"), "pilot"]
        command += ["RUN_DIR=/tmp/demo", f"KM={km}"]
        output = subprocess.check_output(command, text=True)
        return re.search(r"--index_cache (\S+)", output).group(1)

    assert cache("-kmerseek0.6.1") == "/tmp/demo/kmerseek_index-kmerseek0.6.1"
    assert cache("-kmerseek0.6") == "/tmp/demo/kmerseek_index"
    assert cache("") == "/tmp/demo/kmerseek_index"


@pytest.mark.parametrize("km", ["", "-kmerseek0.6", "-kmerseek0.6.1"])
@pytest.mark.parametrize(
    "target, folder",
    [("smoke", "launch-smoke{}"), ("seed-pilot", "launch-pilot{}-pfamseed33_1")],
)
def test_smoke_and_seed_pilot_launch_folders_name_the_version(target, folder, km):
    """Each run overwrites its trace, so versions must not share a launch folder."""
    command = ["make", "-n", "-f", str(PIPELINE / "Makefile"), target]
    command += ["RUN_DIR=/tmp/demo", f"KM={km}"]
    output = subprocess.check_output(command, text=True)
    launch = folder.format(km)
    assert f"mkdir -p {launch} && cd {launch} &&" in output


@pytest.mark.parametrize(
    "km,max_evalue,pr_same_from",
    [
        ("", "", ""),
        ("-kmerseek0.6", "", "region-length-scaled"),
        ("-kmerseek0.6.1", "10", "region-length-scaled"),
    ],
)
def test_launch_passes_the_options_its_kmerseek_version_has(
    km, max_evalue, pr_same_from
):
    # 0.6.1 has --max-evalue; 0.4.0-rc5 and 0.6.0-rc1 have the two filters it replaced.
    command = ["make", "-n", "-f", str(PIPELINE / "Makefile"), "pilot"]
    command += ["RUN_DIR=/tmp/demo", f"KM={km}", "PILOT_RESOURCE_TRACE=/dev/null"]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    # Joined by "=": Nextflow turns an option followed by an empty word into "true".
    assert f'--max_evalue="{max_evalue}"' in output
    assert f'--pr_same_from="{pr_same_from}"' in output


def test_unknown_kmerseek_version_is_refused():
    command = ["make", "-n", "-f", str(PIPELINE / "Makefile"), "pilot", "KM=-x"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "not a known kmerseek version" in result.stderr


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
@pytest.mark.parametrize("half", ["tune", "test"])
@pytest.mark.parametrize("empty_hmmscan", [False, True])
def test_exporter_cli_excludes_partial_unselected_setting(
    tmp_path, use_skip, half, empty_hmmscan
):
    spec = importlib.util.spec_from_file_location(
        "cli_fixture", PIPELINE / "bin/test_score_transfers.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.build(tmp_path)
    # Complete the selected alphabet with a real zero-hit output. The unselected
    # protein20 extend search remains absent. No score or coverage rows are injected.
    slug = "hp_pbotc_1st_ed2.k19.exact.chunk001"
    fixture.write_gz(
        tmp_path / "kmerseek" / (slug + ".transfers.tsv.gz"), fixture.KM_HEADER
    )
    (tmp_path / "stats" / (slug + ".stats.tsv")).write_text(
        "alphabet\tksize\tarm\tchunk\tfitted\n"
        "hp_pbotc_1st_ed2\t19\texact\tchunk001\tyes\n"
    )
    if empty_hmmscan:
        fixture.write_gz(tmp_path / "hmmscan/chunk001.hmmscan.domtbl.gz", "")
    fixture.run(tmp_path, "full", "--read-test-half")
    scores = tmp_path / "full"
    summary = pl.read_csv(scores / "setting_summary.csv")
    zero_tools = ["MMseqs2", "phmmer"] + (
        ["hmmscan Pfam 33.1"] if empty_hmmscan else []
    )
    zero_rows = summary.filter(pl.col("setting").is_in(zero_tools))
    assert zero_rows.height == len(zero_tools)
    assert zero_rows["cutoff_tune"].to_list() == [float("-inf")] * len(zero_tools)
    assert zero_rows["n_calls"].sum() == 0
    assert zero_rows["decoy_rate_test"].sum() == 0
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
        half,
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
    result = pl.read_csv(tmp_path / f"lb/time_split_pfam33_38.{half}.results.csv")
    assert not result["setting"].str.contains("protein20").any()
    assert (
        result.filter(pl.col("setting") == "hp_pbotc_1st_ed2.k19.exact")["value"].sum()
        == 0
    )
    for tool in ["mmseqs2", "hmmer3_phmmer"] + (["hmmscan"] if empty_hmmscan else []):
        rows = result.filter(pl.col("tool") == tool)
        assert rows.height > 0
        assert rows["value"].sum() == 0


@pytest.mark.parametrize("half", ["tune", "test"])
@pytest.mark.parametrize("empty_hmmscan", [False, True])
def test_completed_zero_hit_kmerseek_is_scored_selected_and_exported(
    tmp_path, half, empty_hmmscan
):
    spec = importlib.util.spec_from_file_location(
        "zero_fixture", PIPELINE / "bin/test_score_transfers.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    fixture.build(tmp_path)
    for alphabet, k in [("hp_pbotc_1st_ed2", 19), ("protein20", 5)]:
        for arm in ["exact", "extend"]:
            slug = f"{alphabet}.k{k}.{arm}.chunk001"
            fixture.write_gz(
                tmp_path / "kmerseek" / (slug + ".transfers.tsv.gz"), fixture.KM_HEADER
            )
            (tmp_path / "stats" / (slug + ".stats.tsv")).write_text(
                "alphabet\tksize\tarm\tchunk\tfitted\n"
                f"{alphabet}\t{k}\t{arm}\tchunk001\tyes\n"
            )
    if empty_hmmscan:
        fixture.write_gz(tmp_path / "hmmscan/chunk001.hmmscan.domtbl.gz", "")
    result = fixture.run(
        tmp_path, "scores", *(["--read-test-half"] if half == "test" else [])
    )
    scores = tmp_path / "scores"
    assert pl.read_csv(scores / "setting_coverage.csv")["complete"].sum() == 4
    summary = pl.read_csv(scores / "setting_summary.csv")
    km = summary.filter(pl.col("setting").str.starts_with("kmerseek "))
    assert km.height == 4
    assert km["cutoff_tune"].to_list() == [float("-inf")] * 4
    assert km["n_calls"].sum() == 0
    assert result["kmerseek_settings"] == 4
    assert result["tune_unique_finds"] == 0
    assert result["tune_expected"] == 0
    if half == "test":
        assert km["found_test"].sum() == 0
        assert km["decoy_rate_test"].sum() == 0
        assert result["p4_holds"] is False
    else:
        subprocess.run(
            [
                sys.executable,
                str(PIPELINE / "bin/choose_leaderboard_settings.py"),
                "--scores",
                str(scores),
                "--inputs",
                str(tmp_path / "inputs"),
                "--settings",
                str(tmp_path / "inputs/settings.tsv"),
                "--out",
                str(tmp_path / "chosen"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        chosen = pl.read_csv(
            tmp_path / "chosen/leaderboard_settings.tsv", separator="\t"
        )
        assert set(chosen["alphabet"]) == {"hp_pbotc_1st_ed2", "protein20"}
    subprocess.run(
        [
            sys.executable,
            str(PIPELINE / "bin/leaderboard_rows.py"),
            "--scores",
            str(scores),
            "--inputs",
            str(tmp_path / "inputs"),
            "--settings",
            str(tmp_path / "inputs/settings.tsv"),
            "--kmerseek-version",
            "0.6.0-rc1",
            "--reference-tag",
            "sprot2019_08",
            "--pr-same-from",
            "region-length-scaled",
            "--commit",
            "test",
            "--half",
            half,
            "--out",
            str(tmp_path / "lb"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    exported = pl.read_csv(tmp_path / f"lb/time_split_pfam33_38.{half}.results.csv")
    km_rows = exported.filter(pl.col("tool") == "kmerseek")
    assert km_rows["setting"].n_unique() == 4
    assert km_rows["value"].sum() == 0


def test_validation_import_resolves_source_files_beside_pipeline_module():
    harness = ROOT / "scripts/time-split-validation/score.nf"
    source = harness.read_text()
    included = re.search(
        r"include\s*\{\s*scoreTransfers\s*\}\s*from\s*'([^']+)'", source
    )
    module = (harness.parent / included.group(1)).with_suffix(".nf").resolve()
    assert module == PIPELINE / "main.nf"
    references = re.findall(
        r'\$\{(projectDir|moduleDir)\}/((?:assets|bin)/[^"}]+)', module.read_text()
    )
    assert {path.split("/")[0] for _, path in references} == {"assets", "bin"}
    for root, relative in references:
        assert root == "moduleDir", relative
        assert (module.parent / relative).is_file(), relative
    assert not (harness.parent / "assets").exists()
