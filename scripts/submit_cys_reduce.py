#!/usr/bin/env python3
"""Submit one reduce job per kmerseek hit file of the cys-frameworks phylum run.

Each job runs `nextflow-runs/cys-frameworks/reduce_phylum_hits.sbatch` on one
`phylum.<clade>.<alphabet>.k<ksize>.hits.csv`. Memory and time are set here from the
file's size on disk, using the cys_hp3 reductions of 2026-10-17 (jobs 48306661-48306672):

- memory peaked at about 1.5 times the file (64 GB file, 92.6 GB peak). Asked: 2 times the
  file, at least 32 GB.
- 64 GB was read in 5 min 12 s, about 12 GB a minute on 8 CPUs. Asked: 3 times that, at
  least 1 hour.

Partition by the memory asked, from `sinfo` on 2026-12-13: hns has 12 nodes of 1,024,000 MB
and 3 of 1,536,000 MB; bigmem has 3 nodes of 3 TB or more, with a 1-day limit. An ask of
up to 1,400 GB goes to hns, a larger one to bigmem.

A file whose `*.per_query_counts.parquet` already exists is skipped, so the command can be
run again after a failure without resubmitting what finished.

Usage, on a Sherlock login node:

    scripts/submit_cys_reduce.py --alphabet cys2 --dry-run   # print the table only
    scripts/submit_cys_reduce.py --alphabet cys2
"""

import argparse
import math
import os
import subprocess
from pathlib import Path

GB = 1024**3
MEMORY_PER_FILE_GB = 2.0
MIN_MEMORY_GB = 32
READ_GB_PER_MINUTE = 12.0
TIME_SAFETY = 3
MIN_MINUTES = 60
HNS_MAX_GB = 1400
BIGMEM_MAX_GB = 3900
MAX_TIED_PAIRS = 10_000


def plan(path):
    """Memory, time and partition for one hit file, from its size."""
    size_gb = path.stat().st_size / GB
    mem_gb = max(MIN_MEMORY_GB, 8 * math.ceil(MEMORY_PER_FILE_GB * size_gb / 8))
    minutes = max(
        MIN_MINUTES, 30 * math.ceil(TIME_SAFETY * size_gb / READ_GB_PER_MINUTE / 30)
    )
    partition = "hns" if mem_gb <= HNS_MAX_GB else "bigmem"
    return {
        "file": path.name,
        "size_gb": size_gb,
        "mem_gb": mem_gb,
        "minutes": minutes,
        "partition": partition,
        "fits": mem_gb <= BIGMEM_MAX_GB,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    repo = Path(__file__).resolve().parent.parent
    default_run = (
        Path(os.environ.get("SCRATCH", "/scratch/users/olgabot"))
        / "2024-kmerseek-analysis-cys-frameworks/nextflow-runs/cys-frameworks/run-phylum"
    )
    parser.add_argument("--run", type=Path, default=default_run)
    parser.add_argument("--alphabet", required=True, help="e.g. cys2")
    parser.add_argument(
        "--ksizes", type=int, nargs="*", help="only these k (default: all)"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = sorted(
        (args.run / "results/kmerseek").glob(f"phylum.*.{args.alphabet}.k*.hits.csv")
    )
    if args.ksizes:
        paths = [
            p for p in paths if int(p.name.split(".k")[1].split(".")[0]) in args.ksizes
        ]
    if not paths:
        raise SystemExit(
            f"no {args.alphabet} hit files under {args.run}/results/kmerseek"
        )
    sbatch = repo / "nextflow-runs/cys-frameworks/reduce_phylum_hits.sbatch"
    reducer = repo / "scripts/reduce_cys_framework_hits.py"
    (args.run / "reduced").mkdir(exist_ok=True)

    print(
        f"{'file':45s} {'file GB':>8s} {'ask GB':>7s} {'ask h':>6s} partition  action"
    )
    for path in paths:
        job = plan(path)
        done = (
            args.run
            / "reduced"
            / path.name.replace(".hits.csv", ".per_query_counts.parquet")
        )
        if done.exists():
            action = "skip: already reduced"
        elif not job["fits"]:
            action = f"skip: needs more than {BIGMEM_MAX_GB} GB"
        elif args.dry_run:
            action = "would submit"
        else:
            out = subprocess.run(
                [
                    "sbatch",
                    "--parsable",
                    f"--partition={job['partition']}",
                    f"--mem={job['mem_gb']}G",
                    f"--time={job['minutes']}",
                    f"--chdir={args.run / 'reduced'}",
                    f"--export=ALL,RUN={args.run.resolve()},HITS_FILE={path.name},"
                    f"SCRIPT={reducer},MAX_TIED_PAIRS={MAX_TIED_PAIRS}",
                    str(sbatch),
                ],
                check=True,
                stdout=subprocess.PIPE,
                universal_newlines=True,
            )
            action = f"submitted {out.stdout.strip()}"
        print(
            f"{job['file']:45s} {job['size_gb']:8.1f} {job['mem_gb']:7d} "
            f"{job['minutes'] / 60:6.1f} {job['partition']:9s}  {action}"
        )


if __name__ == "__main__":
    main()
