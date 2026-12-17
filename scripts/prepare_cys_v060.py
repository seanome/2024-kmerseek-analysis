#!/usr/bin/env python3
"""Prepare, but never submit, a separate v0.6.0 cys-framework run."""

import argparse
import csv
import hashlib
import json
import math
import re
import shlex
from pathlib import Path

MODES = {
    "cys2": "run-phylum",
    "cys2-pilot": "pilot",
    "alphabet-pilot": "pilot-alphabets",
}
RC1_IMAGE = "docker.io/olgabot/kmerseek@sha256:98977313015c5894cf19108e8f70115ae1b336926b3cd6edfceb1394c037ff20"
RC1_SHA = "7fc717401f1b08f7454641ded436677ac0b9efb8"
NEXTFLOW = "/share/software/user/open/nextflow/25.04.7/bin/nextflow"


def quantity(text, units):
    parts = re.findall(r"([\d.]+)\s*([A-Za-z]+)", text)
    if not parts or any(unit not in units for _, unit in parts):
        raise ValueError(f"Missing or unrecognised measurement: {text!r}")
    return sum(float(value) * units[unit] for value, unit in parts)


def memory_gb(text):
    return quantity(
        text, {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1, "TB": 1024}
    )


def hours(text):
    return quantity(
        text, {"ms": 1 / 3600000, "s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}
    )


def measure(history, mode, settings):
    traces = sorted((history / MODES[mode]).glob("*.trace.txt"))
    if not traces:
        raise ValueError("No trace history found; refusing guessed resources")
    records = {}
    provenance = []
    for trace in traces:
        provenance.append(
            {
                "path": str(trace),
                "sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
            }
        )
        with trace.open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row["process"] not in ("indexReference", "searchQueries"):
                    continue
                match = re.fullmatch(r"phylum=(\S+) (\S+) k(\d+)", row["tag"])
                if not match:
                    raise ValueError(f"Unrecognised task tag: {row['tag']}")
                clade, alphabet, k = match.groups()
                if (alphabet, int(k)) not in settings:
                    continue
                records.setdefault(
                    (row["process"], clade, alphabet, int(k)), []
                ).append(row)
    clades = ("Arthropoda", "Cnidaria", "Mollusca") if mode == "cys2" else ("Cnidaria",)
    result = {}
    for process in ("indexReference", "searchQueries"):
        for clade in clades:
            for alphabet, k in sorted(settings):
                key = (process, clade, alphabet, k)
                rows = records.get(key, [])
                successes = [
                    i
                    for i, row in enumerate(rows)
                    if row["status"] == "COMPLETED" and row["exit"] == "0"
                ]
                if not successes:
                    raise ValueError(
                        f"No successful measured task for {key}; run a measured pilot first"
                    )
                # A later successful build supersedes failed older builds (the old fit
                # used 700 GB; the fixed cys2 index succeeded with 32 GB).
                i = successes[-1]
                row = rows[i]
                mem = max(memory_gb(row["memory"]), 1.3 * memory_gb(row["peak_rss"]))
                wall = max(hours(row["time"]), 1.5 * hours(row["realtime"]))
                for failure in rows[i + 1 :]:
                    if failure["status"] not in ("CACHED", "COMPLETED"):
                        raise ValueError(
                            f"Unresolved later failure for {key}: inspect {failure['hash']} before restart"
                        )
                mem = math.ceil(mem)
                if 180 < mem < 256:
                    mem = 256
                if mem > 500 or wall > 24:
                    raise ValueError(
                        f"Request exceeds restart limits for {key}: {mem} GB, {wall} h"
                    )
                queue = "bigmem" if mem > 180 else "hns"
                cpus = max(
                    int(row["cpus"]), math.ceil(mem / (64 if queue == "bigmem" else 26))
                )
                tag = f"phylum={clade} {alphabet} k{k}"
                result.setdefault(process, {})[tag] = {
                    "memory_gb": mem,
                    "hours": math.ceil(wall),
                    "cpus": cpus,
                    "queue": queue,
                    "measured_peak": row["peak_rss"],
                    "measured_runtime": row["realtime"],
                    "successful_job": row["native_id"],
                    "earlier_failures": sum(r["status"] == "FAILED" for r in rows[:i]),
                }
    return result, provenance


def prepare(args):
    release = getattr(args, "release", "0.6.0")
    if release == "0.6.0-rc1":
        if args.image and args.image != RC1_IMAGE:
            raise ValueError("RC1 must use its verified image digest")
        args.image = RC1_IMAGE
    repo = Path(__file__).resolve().parents[1]
    source = (
        repo
        / "tables/cys_frameworks"
        / (
            "settings_matched_bits.csv"
            if args.mode == "alphabet-pilot"
            else "settings.csv"
        )
    )
    with source.open() as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [
            r
            for r in reader
            if args.mode == "alphabet-pilot" or r["alphabet"] == "cys2"
        ]
    settings = {(r["alphabet"], int(r["ksize"])) for r in rows}
    resources, provenance = measure(args.history.resolve(), args.mode, settings)
    if args.image and not re.fullmatch(
        r"docker.io/olgabot/kmerseek@sha256:[0-9a-f]{64}", args.image
    ):
        raise ValueError("Use the published v0.6.0 image digest, not a mutable tag")
    out = args.out.resolve()
    # A fresh directory prevents overwriting October outputs or a live launch.
    out.mkdir(parents=True, exist_ok=False)
    with (out / "settings.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    config = "params.restart_resources = new groovy.json.JsonSlurper().parse(new File(launchDir.toString(), 'resources.json'))\n"
    config += "params.kmerseek_sha = null\nprocess.clusterOptions = ''\nexecutor.queueSize = 200\n"
    if release == "0.6.0-rc1":
        config += "params.kmerseek_sha = '" + RC1_SHA + "'\n"
    config += "params.pr_same_from = 'region-length-scaled'\n"
    for process in resources:
        config += f"process {{ withName: '{process}' {{\n"
        for directive, field, suffix in (
            ("memory", "memory_gb", ".GB"),
            ("time", "hours", ".h"),
            ("cpus", "cpus", ""),
            ("queue", "queue", ""),
        ):
            config += f'    {directive} = {{ params.restart_resources.{process}["phylum=${{excluded}} ${{alphabet}} k${{ksize}}"].{field}{suffix} }}\n'
        config += "    maxForks = 200\n    maxRetries = 0\n    errorStrategy = 'terminate'\n} }\n"
    (out / "restart.config").write_text(config)
    for process, tasks in resources.items():
        for tag, r in tasks.items():
            print(
                f"{process}\t{tag}\t{r['memory_gb']} GB\t{r['hours']} h\t{r['cpus']} CPUs\t{r['queue']}"
            )
    if not args.image:
        print(
            "Resources prepared only. Supply the published v0.6.0 image digest to generate a job script. Nothing submitted."
        )
        return
    image = args.image
    command = [
        NEXTFLOW,
        "run",
        str(repo / "nextflow-runs/cys-frameworks/main.nf"),
        "-profile",
        "sherlock",
        "-c",
        str(out / "restart.config"),
        "--settings",
        str(out / "settings.csv"),
        "--kmerseek_image",
        image,
        "--swissprot_fasta",
        str(args.data.resolve() / "uniprot_sprot.fasta.gz"),
        "--reference_entries",
        str(args.data.resolve() / "reference_entries.csv"),
        "--level",
        "phylum",
        "--outdir",
        str(out / "results"),
    ]
    if args.mode != "cys2":
        command += [
            "--only",
            "Cnidaria",
            "--sample_non_toxins",
            "20000",
            "--queries_per_framework",
            "10",
        ]
    if release == "0.6.0-rc1":
        interface_checks = f"""apptainer exec "$image" cat /etc/kmerseek_git_sha > kmerseek.source.txt
grep -qx '{RC1_SHA}' kmerseek.source.txt
grep -q -- '--pr-same-from' search.help.txt
"""
    else:
        interface_checks = """grep -q -- '--max-evalue' search.help.txt
if grep -q -- '--max-query-pvalue' search.help.txt; then
    echo 'This image predates PR 179; refusing mixed release scope' >&2
    exit 1
fi
"""
    batch = f"""#!/bin/bash
#SBATCH --job-name=cys-v060-{args.mode}
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=head.%j.log
set -euo pipefail
cd {shlex.quote(str(out))}
module load biology nextflow/25.04.7
command -v apptainer >/dev/null
test -s {shlex.quote(str(args.data.resolve() / "uniprot_sprot.fasta.gz"))}
test -s {shlex.quote(str(args.data.resolve() / "reference_entries.csv"))}
export NXF_OPTS='-Xms512m -Xmx6g'
export APPTAINER_CACHEDIR="${{SCRATCH:?}}/apptainer_cache/oci"
export APPTAINER_TMPDIR="${{L_SCRATCH_JOB:?}}"
mkdir -p "$APPTAINER_CACHEDIR"
image={shlex.quote('docker://' + image)}
apptainer exec "$image" kmerseek --version | tee kmerseek.version.txt
grep -qx 'kmerseek 0.6.0' kmerseek.version.txt
apptainer exec "$image" kmerseek search --help > search.help.txt
{interface_checks}
exec {" ".join(shlex.quote(part) for part in command)}
"""
    (out / "run.sbatch").write_text(batch)
    print(
        "Prepared run.sbatch. Nothing submitted. Check resources and image provenance before submission."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        required=True,
        help="Old cys-frameworks pipeline directory",
    )
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--release", choices=("0.6.0", "0.6.0-rc1"), default="0.6.0")
    parser.add_argument(
        "--out", type=Path, required=True, help="New launch directory; must not exist"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--image", help="Published v0.6.0 Docker image pinned by sha256 digest"
    )
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
