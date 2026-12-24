"""Plan and submit the UniRef k-mer occupancy jobs on Sherlock, chained by dependencies.

    python3 scripts/kmer_occupancy_sherlock.py plan                # table only, submits nothing
    python3 scripts/kmer_occupancy_sherlock.py submit              # all three UniRef levels
    python3 scripts/kmer_occupancy_sherlock.py submit --levels uniref50

Run from the repository root on a Sherlock login node (submitting is light work). The
login node's own python3 (3.6) is enough: no module is needed.

Chain, per UniRef level:

    build (once), fetch level -> windows level -> count level/alphabet (24 jobs) -> merge (once)

Every job is submitted with `sbatch --parsable`, and each waits on the jobs before it with
`--dependency=afterok:...`. `--kill-on-invalid-dep=yes` cancels the waiting jobs when one of
those fails. `singleton` makes a job wait for an earlier job with the same name, so running
submit twice does not make two jobs write the same files. Each build is copied to its own path,
<outdir>/bin/kmer_occupancy.<build job id>, so a later build cannot change the program under
jobs that are still waiting.

This script prints two tables: the requests of the build, fetch, windows and merge jobs, with
the longest time each took in the first full run, and the requests of the count jobs. Those
are worked out as follows.
Memory: the last k counted, k_bound, is the first k with fewer windows than half of the possible
k-mers. n_windows(k) is not known before the windows job runs, so the plan uses the residue
count from seqkit (PR 257, docs/figure1b/counts/<level>/seqkit_stats.tsv) as an upper bound on
it. That makes the planned k_bound at least the true one, so the planned bitmap memory is an
upper bound.
Time: in the 72 UniRef count logs of release 2026_04 (results/kmer_occupancy/raw/uniref*/
log_*.tsv, 16 threads) the slowest run read 1.13e7 residues per second (uniref100,
hp_thomas_dill_no_c2) and the median 3.49e7. The plan assumes 1.1e7, doubles the time that
gives, and adds an hour.
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import (  # noqa: E402
    DATABASES,
    DEFAULT_ALPHABETS,
    read_alphabets,
    read_tsv,
)

RELEASE = "2026_04"
# Residues (seqkit sum_len, which includes non-standard ones), release 2026_04, from
# PR 257's docs/figure1b/counts/<level>/seqkit_stats.tsv.
RESIDUES = {
    "uniref50": 12_727_386_480,
    "uniref90": 46_791_580_351,
    "uniref100": 94_125_002_843,
}
CPUS = 16
RATE = 1.1e7  # residues per second on CPUS threads: the slowest logged run, see above
NORMAL_MAX_GB = 240  # above this, use bigmem
SB = "tools/kmer_occupancy/sherlock"
# job: time, CPUs, memory, and what it took in the first full run (sacct, read 2026-12-22)
OTHER_JOBS = {
    "build": ("01:00:00", 8, "8G", "4 min 30 s"),
    "fetch": ("06:00:00", 4, "8G", "45 min (uniref100); retries end after 4 h"),
    "windows": ("04:00:00", CPUS, "16G", "3 min 13 s and 1.3 GB (uniref100)"),
    "merge": ("01:00:00", 2, "4G", "24 s"),
}


def request(job):
    time, cpus, mem, _took = OTHER_JOBS[job]
    return ["--partition", "normal", "--time", time] + [
        "--cpus-per-task",
        str(cpus),
        "--mem",
        mem,
    ]


def plan_one(a, residues):
    """k_bound, bits and GiB for one alphabet, with residues as the n_windows bound."""
    k = next(k for k in range(1, 65) if 2 * residues < a**k)
    bits = sum(a**j for j in range(1, k + 1))
    return k, bits, bits / 8 / 2**30


def plan(levels):
    rows = []
    for level in levels:
        r = RESIDUES[level]
        hours = math.ceil(2 * r / RATE / 3600) + 1
        for name, a, _classes in read_alphabets(DEFAULT_ALPHABETS):
            k, bits, gib = plan_one(a, r)
            mem = math.ceil(gib * 1.05 + 8)
            part = "normal" if mem <= NORMAL_MAX_GB else "bigmem"
            rows.append(
                dict(
                    level=level,
                    alphabet=name,
                    a=a,
                    k_bound=k,
                    bits=bits,
                    gib=gib,
                    mem_gb=mem,
                    hours=hours,
                    partition=part,
                )
            )
    return rows


def print_plan(rows):
    print("job\ttime\tCPUs\tmem\tlongest_so_far")
    for name, values in OTHER_JOBS.items():
        print("\t".join([name] + [str(v) for v in values]))
    print()
    print(
        "level\talphabet\tletters\tk_bound_planned\tbitmap_GiB\tmem_GB\ttime_h\tpartition"
    )
    for r in rows:
        print(
            f"{r['level']}\t{r['alphabet']}\t{r['a']}\t{r['k_bound']}\t{r['gib']:.1f}\t"
            f"{r['mem_gb']}\t{r['hours']}\t{r['partition']}"
        )


def other_releases(raw_folders, levels):
    """Databases the merge would add to `levels` whose recorded release is not RELEASE."""
    found = []
    for db in DATABASES:
        if db in levels:
            continue
        for folder in raw_folders:
            path = Path(folder) / db / "input.tsv"
            if path.exists():
                release = read_tsv(path)[0]["release"]
                if release != RELEASE:
                    found.append(f"{db} {release}")
                break
    return found


SUBMITTED = []  # job ids queued so far, to show if a later submission is refused


def sbatch(args, dry):
    cmd = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes"] + args
    print("+", " ".join(cmd), flush=True)
    if dry:
        return (
            f"<{args[args.index('--job-name') + 1] if '--job-name' in args else 'job'}>"
        )
    # Only stdout is captured, so sbatch's own error message reaches the terminal.
    # universal_newlines, not text: the login node has Python 3.6.
    done = subprocess.run(cmd, stdout=subprocess.PIPE, universal_newlines=True)
    if done.returncode:
        print("sbatch refused the job above (its message is just before this).")
        if SUBMITTED:
            print(f"{len(SUBMITTED)} jobs are already queued. To cancel them:")
            print("scancel " + " ".join(SUBMITTED))
        sys.exit(1)
    job = done.stdout.strip().split(";")[0]
    SUBMITTED.append(job)
    return job


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["plan", "submit"])
    p.add_argument(
        "--levels",
        nargs="+",
        default=["uniref50", "uniref90", "uniref100"],
        choices=["uniref50", "uniref90", "uniref100"],
    )
    p.add_argument(
        "--outdir",
        default=os.path.expanduser("~/kmer_occupancy"),
        help="results go here, in home, because $SCRATCH is purged",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="print the sbatch commands only"
    )
    p.add_argument(
        "--allow-mixed-releases",
        action="store_true",
        help="submit, and merge, even when the other databases are from another release",
    )
    args = p.parse_args(argv)

    rows = plan(args.levels)
    print_plan(rows)
    if args.action == "plan":
        return 0
    if not Path(SB).is_dir():
        sys.exit("run from the repository root")
    scratch = os.environ.get("SCRATCH")
    if not scratch:
        if not args.dry_run:
            sys.exit("$SCRATCH is not set; run on Sherlock")
        scratch = "$SCRATCH"
    raw = f"{args.outdir}/raw"
    logs = f"{args.outdir}/logs"
    repo_raw = "results/kmer_occupancy/raw"
    mixed = other_releases([raw, repo_raw], args.levels)
    if mixed and not args.allow_mixed_releases:
        sys.exit(
            f"these jobs count release {RELEASE}, but the merge job would add "
            f"{', '.join(mixed)} and stop. Count those on {RELEASE} first and put them in "
            f"{repo_raw}, or pass --allow-mixed-releases. Nothing was submitted."
        )
    if not args.dry_run:
        os.makedirs(logs, exist_ok=True)
    common = ["--output", f"{logs}/%x.%j.out"]

    build = sbatch(
        common
        + [
            "--job-name",
            "occ-build",
        ]
        + request("build")
        + ["--dependency=singleton", f"{SB}/build.sbatch", f"{args.outdir}/bin"],
        args.dry_run,
    )
    binary = f"{args.outdir}/bin/kmer_occupancy.{build}"
    counts = []
    for level in args.levels:
        fetch = sbatch(
            common
            + [
                "--job-name",
                f"occ-fetch-{level}",
            ]
            + request("fetch")
            + ["--dependency=singleton", f"{SB}/fetch_uniref.sbatch", level],
            args.dry_run,
        )
        fasta = f"{scratch}/uniprot/{RELEASE}/uniref/{level}/{level}.fasta"
        run_args = [
            "--database",
            level,
            "--release",
            RELEASE,
            "--fasta",
            fasta,
            "--outdir",
            raw,
            "--skip-sha256",
            "--threads",
            str(CPUS),
            "--bin",
            binary,
        ]
        windows = sbatch(
            common
            + [
                "--job-name",
                f"occ-windows-{level}",
            ]
            + request("windows")
            + [
                f"--dependency=afterok:{build}:{fetch},singleton",
                f"{SB}/run.sbatch",
            ]
            + run_args
            + ["--windows-only"],
            args.dry_run,
        )
        for r in (x for x in rows if x["level"] == level):
            counts.append(
                sbatch(
                    common
                    + [
                        "--job-name",
                        f"occ-{level}-{r['alphabet']}",
                        "--partition",
                        r["partition"],
                        "--time",
                        f"{r['hours']:02d}:00:00",
                        "--cpus-per-task",
                        str(CPUS),
                        "--mem",
                        f"{r['mem_gb']}G",
                        f"--dependency=afterok:{windows},singleton",
                        f"{SB}/run.sbatch",
                    ]
                    + run_args
                    + ["--alphabets", r["alphabet"], "--max-bits", str(r["bits"])],
                    args.dry_run,
                )
            )
    sbatch(
        common
        + [
            "--job-name",
            "occ-merge",
        ]
        + request("merge")
        + [
            "--dependency=afterok:" + ":".join(counts) + ",singleton",
            f"{SB}/merge.sbatch",
            "--raw",
            raw,
            repo_raw,
            "--out",
            f"{args.outdir}/merged",
            "--bin",
            binary,
        ]
        + (["--allow-mixed-releases"] if args.allow_mixed_releases else []),
        args.dry_run,
    )
    print(f"results: {raw}; logs: {logs}; merged tables: {args.outdir}/merged")
    print(
        "next, after occ-merge has finished: copy the counts into the repository, see "
        "tools/kmer_occupancy/README.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
