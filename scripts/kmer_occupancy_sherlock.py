"""Plan and submit the UniRef k-mer occupancy jobs on Sherlock, chained by dependencies.

    python3 scripts/kmer_occupancy_sherlock.py plan                # table only, submits nothing
    python3 scripts/kmer_occupancy_sherlock.py submit              # all three UniRef levels
    python3 scripts/kmer_occupancy_sherlock.py submit --levels uniref50

Run from the repository root on a Sherlock login node (submitting is light work).

Chain, per UniRef level:

    build (once) ─┐
    fetch level ──┴─► windows level ──► count level/alphabet (24 jobs) ──┐
                                                                         └─► merge (once)

Every job is submitted with `sbatch --parsable`, and each waits on the jobs before it with
`--dependency=afterok:...`, so a failure stops what depends on it.

Memory and time come from the table this script prints. n_windows(k) is not known before
the windows job runs, so the plan uses the residue count from seqkit (PR 257,
docs/figure1b/counts/<level>/seqkit_stats.tsv) as an upper bound on it. That makes the
planned k_bound at least the true one, so the planned bitmap memory is an upper bound.
Time: the counter ran 7.4e7 residues per second on 16 laptop threads with 4 GiB of
bitmaps (Swiss-Prot, hp_lehninger2, k up to 34). The plan assumes 1.5e7 per second on 16
Sherlock threads (5 times slower, for bitmaps up to 250 GiB), doubles it, and adds an hour.
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import DEFAULT_ALPHABETS, read_alphabets  # noqa: E402

RELEASE = "2026_04"
# Residues (seqkit sum_len, which includes non-standard ones) and records, release 2026_04,
# from PR 257's docs/figure1b/counts/<level>/seqkit_stats.tsv.
RESIDUES = {
    "uniref50": 12_727_386_480,
    "uniref90": 46_791_580_351,
    "uniref100": 94_125_002_843,
}
RECORDS = {"uniref50": 41_243_524, "uniref90": 125_724_408, "uniref100": 227_086_028}
FASTA_GZ_GB = {"uniref50": 9.2, "uniref90": 32.7, "uniref100": 63.1}
CPUS = 16
RATE = 1.5e7  # residues per second on CPUS threads, planning value
NORMAL_MAX_GB = 240  # above this, use bigmem
SB = "tools/kmer_occupancy/sherlock"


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
    print(
        "level\talphabet\tletters\tk_bound_planned\tbitmap_GiB\tmem_GB\ttime_h\tpartition"
    )
    for r in rows:
        print(
            f"{r['level']}\t{r['alphabet']}\t{r['a']}\t{r['k_bound']}\t{r['gib']:.1f}\t"
            f"{r['mem_gb']}\t{r['hours']}\t{r['partition']}"
        )


def sbatch(args, dry):
    cmd = ["sbatch", "--parsable"] + args
    print("+", " ".join(cmd), flush=True)
    if dry:
        return (
            f"<{args[args.index('--job-name') + 1] if '--job-name' in args else 'job'}>"
        )
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
    return out.split(";")[0]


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
    args = p.parse_args(argv)

    rows = plan(args.levels)
    print_plan(rows)
    if args.action == "plan":
        return 0
    if not Path(SB).is_dir():
        sys.exit("run from the repository root")
    scratch = os.environ.get("SCRATCH")
    if not scratch and not args.dry_run:
        sys.exit("$SCRATCH is not set; run on Sherlock")
    raw = f"{args.outdir}/raw"
    logs = f"{args.outdir}/logs"
    os.makedirs(logs, exist_ok=True)
    common = ["--output", f"{logs}/%x.%j.out"]

    build = sbatch(
        common
        + [
            "--job-name",
            "occ-build",
            "--partition",
            "normal",
            "--time",
            "01:00:00",
            "--cpus-per-task",
            "8",
            "--mem",
            "8G",
            f"{SB}/build.sbatch",
        ],
        args.dry_run,
    )
    counts = []
    for level in args.levels:
        fetch = sbatch(
            common
            + [
                "--job-name",
                f"occ-fetch-{level}",
                "--partition",
                "normal",
                "--time",
                "06:00:00",
                "--cpus-per-task",
                "4",
                "--mem",
                "8G",
                f"{SB}/fetch_uniref.sbatch",
                level,
            ],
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
        ]
        windows = sbatch(
            common
            + [
                "--job-name",
                f"occ-windows-{level}",
                "--partition",
                "normal",
                "--time",
                "04:00:00",
                "--cpus-per-task",
                str(CPUS),
                "--mem",
                "16G",
                f"--dependency=afterok:{build}:{fetch}",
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
                        f"--dependency=afterok:{windows}",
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
            "--partition",
            "normal",
            "--time",
            "01:00:00",
            "--cpus-per-task",
            "2",
            "--mem",
            "4G",
            "--dependency=afterok:" + ":".join(counts),
            f"{SB}/merge.sbatch",
            "--raw",
            raw,
            "results/kmer_occupancy/raw",
            "--out",
            f"{args.outdir}/merged",
        ],
        args.dry_run,
    )
    print(f"results: {raw}; logs: {logs}; merged tables: {args.outdir}/merged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
