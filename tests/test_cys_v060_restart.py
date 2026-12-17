"""Regression checks for the v0.6.0 cys restart, without running kmerseek."""

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


restart = load("prepare_cys_v060")
reducer = load("reduce_cys_framework_hits")


def test_evalue_ranking_without_poisson_columns(tmp_path):
    path = tmp_path / "phylum.Cnidaria.cys2.k16.hits.csv"
    fields = [
        "query_name",
        "target_name",
        "region_evalue",
        "region_ka_bits",
        "containment",
        "n_intersecting_hashes",
        "region_length",
        "region_subseq",
        "target_subseq",
        "moltype_seq",
    ]
    with path.open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for target, evalue, shared in [
            ("BEST", "1e-12", 1),
            ("WORSE", "1e-3", 99),
            ("UNFIT", "inf", 999),
        ]:
            writer.writerow(
                [
                    "Q",
                    f"sp|{target}|TEST",
                    evalue,
                    "inf",
                    0.5,
                    shared,
                    16,
                    "CCCC",
                    "CCCC",
                    "cccc",
                ]
            )
    pairs = reducer.reduce_hits(path)
    assert pairs["best_region_poisson_score"].null_count() == 3
    assert pairs["query_poisson_pvalue"].null_count() == 3
    assert reducer.top_groups(pairs, 1)["target_accession"].to_list() == ["BEST"]
    assert reducer.top_groups(pairs, 3)["target_accession"].to_list() == [
        "BEST",
        "WORSE",
        "UNFIT",
    ]
    with pytest.raises(SystemExit, match="every region E-value"):
        reducer.top_groups(pairs.filter(pairs["target_accession"] == "UNFIT"), 1)
    # Old output still preserves its Poisson diagnostics without using them to rank.
    lines = path.read_text().splitlines()
    path.write_text(
        lines[0]
        + ",query_poisson_pvalue,region_poisson_score\n"
        + "\n".join(line + ",0.001,307.6526555685888" for line in lines[1:])
        + "\n"
    )
    old = reducer.reduce_hits(path)
    assert old["best_region_poisson_score"].null_count() == 0
    assert reducer.top_groups(old, 1)["target_accession"].to_list() == ["BEST"]
    path.write_text(path.read_text().replace("region_evalue", "missing_evalue"))
    with pytest.raises(Exception, match="region_evalue"):
        reducer.reduce_hits(path)


def write_trace(root, rows):
    path = root / "pilot" / "test.trace.txt"
    path.parent.mkdir()
    fields = [
        "process",
        "tag",
        "status",
        "exit",
        "memory",
        "time",
        "peak_rss",
        "realtime",
        "cpus",
        "native_id",
        "hash",
    ]
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def row(process, **changes):
    data = dict(
        process=process,
        tag="phylum=Cnidaria cys2 k12",
        status="COMPLETED",
        exit="0",
        memory="32 GB",
        time="4h",
        peak_rss="10 GB",
        realtime="20m",
        cpus="8",
        native_id="123",
        hash="ab/cd",
    )
    data.update(changes)
    return data


def test_new_success_supersedes_old_fit_failure_and_adds_headroom(tmp_path):
    write_trace(
        tmp_path,
        [
            row(
                "indexReference",
                status="FAILED",
                exit="137",
                memory="700 GB",
                peak_rss="-",
            ),
            row("indexReference"),
            row(
                "searchQueries",
                memory="360 GB",
                peak_rss="354.2 GB",
                realtime="3h 20m 48s",
            ),
        ],
    )
    resources, provenance = restart.measure(tmp_path, "cys2-pilot", {("cys2", 12)})
    tag = "phylum=Cnidaria cys2 k12"
    assert resources["indexReference"][tag]["memory_gb"] == 32
    assert resources["searchQueries"][tag]["memory_gb"] == 461
    assert resources["searchQueries"][tag]["hours"] == 6
    assert len(provenance[0]["sha256"]) == 64


def test_later_failure_blocks_restart(tmp_path):
    write_trace(
        tmp_path,
        [
            row("indexReference"),
            row("searchQueries"),
            row("searchQueries", status="FAILED", exit="137"),
        ],
    )
    with pytest.raises(ValueError, match="Unresolved later failure"):
        restart.measure(tmp_path, "cys2-pilot", {("cys2", 12)})


def test_missing_history_blocks_restart(tmp_path):
    with pytest.raises(ValueError, match="No trace history"):
        restart.measure(tmp_path, "cys2", {("cys2", 12)})


def test_unmeasured_setting_blocks_restart(tmp_path):
    write_trace(tmp_path, [row("indexReference"), row("searchQueries")])
    with pytest.raises(ValueError, match="No successful measured task"):
        restart.measure(tmp_path, "cys2-pilot", {("cys2", 16)})


def test_preparation_refuses_mutable_image_and_existing_directory(tmp_path):
    from argparse import Namespace

    rows = [
        row(process, tag=f"phylum=Cnidaria cys2 k{k}")
        for process in ("indexReference", "searchQueries")
        for k in (12, 16, 20, 24, 28)
    ]
    write_trace(tmp_path, rows)
    args = Namespace(
        history=tmp_path,
        mode="cys2-pilot",
        out=tmp_path / "output",
        data=tmp_path / "data",
        image="docker.io/olgabot/kmerseek:0.6.0",
    )
    with pytest.raises(ValueError, match="digest"):
        restart.prepare(args)
    assert not args.out.exists()
    args.image = None
    restart.prepare(args)
    assert not (args.out / "run.sbatch").exists()
    with pytest.raises(FileExistsError):
        restart.prepare(args)


def test_prepared_job_has_release_guards_and_no_resume(tmp_path):
    import subprocess
    from argparse import Namespace

    rows = [
        row(process, tag=f"phylum=Cnidaria cys2 k{k}")
        for process in ("indexReference", "searchQueries")
        for k in (12, 16, 20, 24, 28)
    ]
    write_trace(tmp_path, rows)
    args = Namespace(
        history=tmp_path,
        mode="cys2-pilot",
        out=tmp_path / "output",
        data=tmp_path / "data",
        image="docker.io/olgabot/kmerseek@sha256:" + "0" * 64,
    )
    restart.prepare(args)
    job = args.out / "run.sbatch"
    subprocess.run(["bash", "-n", str(job)], check=True)
    text = job.read_text()
    assert "grep -qx 'kmerseek 0.6.0'" in text
    assert "--max-query-pvalue" in text
    assert "-resume" not in text
    assert "--account" not in text
    assert "--only Cnidaria" in text


def test_rc1_uses_verified_digest_and_source_without_pr179_guard(tmp_path):
    from argparse import Namespace
    import subprocess

    rows = [
        row(process, tag=f"phylum=Cnidaria cys2 k{k}")
        for process in ("indexReference", "searchQueries")
        for k in (12, 16, 20, 24, 28)
    ]
    write_trace(tmp_path, rows)
    args = Namespace(
        history=tmp_path,
        mode="cys2-pilot",
        out=tmp_path / "output",
        data=tmp_path / "data",
        image=None,
        release="0.6.0-rc1",
    )
    restart.prepare(args)
    job = args.out / "run.sbatch"
    subprocess.run(["bash", "-n", str(job)], check=True)
    text = job.read_text()
    assert restart.RC1_IMAGE in text
    assert restart.RC1_SHA in text
    assert "--max-query-pvalue" not in text
    assert "--pr-same-from" in text
    assert "region-length-scaled" in (args.out / "restart.config").read_text()
    args.out = tmp_path / "wrong"
    args.image = "docker.io/olgabot/kmerseek@sha256:" + "0" * 64
    with pytest.raises(ValueError, match="verified image digest"):
        restart.prepare(args)
