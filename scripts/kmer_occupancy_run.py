"""Run the k-mer occupancy counter on one protein database.

For one database FASTA this runs `kmer_occupancy windows` once (n_windows for k = 1..64,
the 20 residue counts, non-standard residues, records), then `kmer_occupancy count` once
per alphabet. Outputs go to <outdir>/<database>/:

    windows.tsv                 output of `windows`
    count_<alphabet>.tsv        output of `count`
    log_<alphabet>.tsv          run time and speed of `count`
    input.tsv                   database, release, FASTA path, sha256, bytes, and the
                                counting version windows.tsv was made with
    alphabets.tsv               copy of the alphabets file the counts are made with
    download_record.tsv         copy of the UniRef download record, when there is one

Files that exist are reused, so a stopped run can be continued. Before reusing anything the
script compares the request with input.tsv (release, bytes, and sha256 when both are known)
and alphabets.tsv (residue groups), and stops when they differ. To count another FASTA or
release, give another --outdir or delete the database's folder. An alphabet that is not in
alphabets.tsv yet is added to it and counted. A count file that was cut short, or that was
made under other counting rules (COUNTING_VERSION in lib.rs), is counted again. windows.tsv
is also made again when its counting version differs.

The committed counts were made in Sherlock jobs (Sherlock is Stanford's computing cluster):
UniRef50/90/100 with one alphabet per job (--alphabets), Swiss-Prot and human in one job. For
Swiss-Prot and human the script also runs on a laptop.

Example, which reuses the committed counts when they are finished:
    python scripts/kmer_occupancy_run.py --database swissprot --release 2026_04 \
        --fasta ~/data/uniprot/2026_04/uniprot_sprot.fasta.gz --max-bits 34359738368
"""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BIN = REPO / "tools/kmer_occupancy/target/release/kmer_occupancy"
DEFAULT_ALPHABETS = REPO / "tools/kmer_occupancy/alphabets_24.tsv"
DEFAULT_OUT = REPO / "results/kmer_occupancy/raw"
STOP_REASONS = ["windows_below_half_of_possible", "memory_limit"]  # as in lib.rs
DATABASES = ["human", "swissprot", "uniref50", "uniref90", "uniref100"]
# The Swiss-Prot file check C2 reads. The test and the report both take it from here.
C2_FASTA = "~/data/uniprot/2026_04/uniprot_sprot.fasta.gz"
# The databases drawn together in one plot, from top to bottom.
COMPARE = ["human", "swissprot", "uniref50"]


def read_alphabets(path):
    """Return a list of (alphabet, n_letters, classes) from alphabets_24.tsv."""
    rows = []
    with open(path) as f:
        lines = [x for x in f if not x.startswith("#")]
    header = lines[0].rstrip("\n").split("\t")
    assert header == ["alphabet", "n_letters", "classes"], header
    for line in lines[1:]:
        name, n, classes = line.rstrip("\n").split("\t")
        rows.append((name, int(n), classes))
    return rows


def read_tsv(path):
    """Rows of a TSV with a header, as dicts. Lines starting with # are skipped."""
    with open(path) as f:
        lines = [x.rstrip("\n").split("\t") for x in f if not x.startswith("#")]
    return [dict(zip(lines[0], x)) for x in lines[1:]]


# The two tables that every script after the merge reads.
TABLES = ("kmer_occupancy.tsv", "kmer_occupancy_summary.tsv")


def refuse_old_names(results, names=TABLES):
    """Stop when one of the tables that the caller reads (names) is from before PR 287, which
    said nullomer in column names and in one file name."""
    todo = []
    for name in names:
        new = path = results / name
        if not new.exists():
            path = results / name.replace("nullpeptide", "nullomer")
        if not path.exists():
            continue
        with open(path, errors="replace") as f:
            if "nullomer" in next((x for x in f if not x.startswith("#")), ""):
                todo.append(
                    f"perl -pi -e 's/nullomer/nullpeptide/g unless /^#/ || $n++' {shlex.quote(str(path))}"
                )
        if path != new:
            todo.append(f"/bin/mv {shlex.quote(str(path))} {shlex.quote(str(new))}")
    if todo:
        sys.exit(
            f"{results} has tables from before PR 287, which say nullomer in their column names "
            "or file names. To change that to nullpeptide, run\n    "
            + "\n    ".join(todo)
        )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def count_problem(folder, name):
    """Why the count of alphabet `name` in `folder` cannot be used, or None if it can."""
    path = folder / f"count_{name}.tsv"
    if not path.exists():
        return "missing"
    rows = read_tsv(path)
    # A file cut inside its last word still has a stop_reason, so compare with the two known.
    if not rows or rows[-1].get("stop_reason") not in STOP_REASONS:
        return "cut short"
    if [r["k"] for r in rows] != [str(i + 1) for i in range(len(rows))]:
        return "lacks some k"
    log = folder / f"log_{name}.tsv"
    if not log.exists() or not read_tsv(log):
        return f"without its log, {log.name}"
    return None


def logged_version(folder, name):
    """Counting version of a count. Logs made before that column existed are version 1."""
    log = read_tsv(folder / f"log_{name}.tsv")[0]
    return log.get("counting_version", "1")


def counting_version(binary):
    cmd = [str(binary), "counting-version"]
    out = subprocess.run(
        cmd, stdout=subprocess.PIPE, universal_newlines=True, check=True
    )
    return out.stdout.strip()


def check_record(out, release, n_bytes, digest, alphabets, alphabets_file):
    """Stop unless the files in `out` were made from this FASTA, release and alphabets.
    Return the alphabets that `out` has no record of."""
    advice = f"Give another --outdir, or delete {out} to count again."
    if not (out / "input.tsv").exists():
        sys.exit(f"{out} has windows.tsv but no input.tsv. {advice}")
    if not (out / "alphabets.tsv").exists():
        sys.exit(
            f"{out} has windows.tsv but no alphabets.tsv, the record of the residue groups. "
            f"If you know its counts were made with the groups in {alphabets_file}, copy that "
            f"file to {out / 'alphabets.tsv'} and run this again. Otherwise: {advice}"
        )
    old = read_tsv(out / "input.tsv")[0]
    wrong = []
    if old["release"] != release:
        wrong.append(f"release {old['release']}, not {release}")
    if int(old["bytes"]) != n_bytes:
        wrong.append(f"a FASTA of {old['bytes']} bytes, not {n_bytes}")
    if "not_computed" not in (old["sha256"], digest) and old["sha256"] != digest:
        wrong.append(f"a FASTA with sha256 {old['sha256']}, not {digest}")
    groups = {
        name: classes for name, _n, classes in read_alphabets(out / "alphabets.tsv")
    }
    new = []
    for name, n, classes in alphabets:
        if name not in groups:
            if (out / f"count_{name}.tsv").exists():
                wrong.append(f"unrecorded groups for {name}")
            new.append((name, n, classes))
        elif groups[name] != classes:
            wrong.append(f"{name} = {groups[name]}, not {classes}")
    if wrong:
        sys.exit(f"{out} was made with " + "; ".join(wrong) + f". {advice}")
    return new


def make_windows(binary, fasta, threads, tmp):
    cmd = [binary, "windows", "--fasta", fasta, "--out", tmp, "--threads", threads]
    run(cmd)


def write_input(out, row):
    """Write input.tsv from a dict, in one step, so it is never half written."""
    tmp = out / "input.tsv.partial"
    tmp.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    os.replace(tmp, out / "input.tsv")


def alphabet_lines(alphabets):
    return "".join(f"{name}\t{n}\t{classes}\n" for name, n, classes in alphabets)


def why_count(out, name, n_letters, max_bits, version):
    """Why alphabet `name` has to be counted, or None if its count file can be reused."""
    problem = count_problem(out, name)
    if problem:
        return problem
    old = logged_version(out, name)
    if old != version:
        return f"made with counting version {old}, now {version}"
    last = read_tsv(out / f"count_{name}.tsv")[-1]
    if last["stop_reason"] == "memory_limit":
        next_k = int(last["k"]) + 1
        if sum(n_letters**j for j in range(1, next_k + 1)) <= max_bits:
            return "stopped at a smaller memory limit"
    return None


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--database",
        required=True,
        choices=DATABASES,
    )
    p.add_argument(
        "--release",
        required=True,
        help="release label written to the tables, e.g. 2026_04",
    )
    p.add_argument("--fasta", required=True, type=Path)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    p.add_argument(
        "--alphabets", nargs="+", help="only these alphabets (default: all 24)"
    )
    p.add_argument(
        "--max-bits", type=int, default=1 << 35, help="total bitmap bits per count run"
    )
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument(
        "--skip-sha256",
        action="store_true",
        help="do not hash the FASTA (slow on UniRef)",
    )
    p.add_argument("--windows-only", action="store_true")
    args = p.parse_args(argv)

    all_alphabets = alphabets = read_alphabets(args.alphabets_file)
    if args.alphabets:
        missing = set(args.alphabets) - {a[0] for a in alphabets}
        if missing:
            sys.exit(f"unknown alphabets: {sorted(missing)}")
        alphabets = [a for a in alphabets if a[0] in set(args.alphabets)]

    out = args.outdir / args.database
    fasta = args.fasta.expanduser().resolve()
    n_bytes = fasta.stat().st_size
    digest = "not_computed" if args.skip_sha256 else sha256(fasta)
    out.mkdir(parents=True, exist_ok=True)

    version = counting_version(args.bin)
    windows = out / "windows.tsv"
    tmp = windows.with_suffix(".tsv.partial")
    if windows.exists():
        new = check_record(
            out, args.release, n_bytes, digest, alphabets, args.alphabets_file
        )
        if new:
            print("new alphabets:", ", ".join(a[0] for a in new), flush=True)
            with open(out / "alphabets.tsv", "a") as f:
                f.write(alphabet_lines(new))
        record = read_tsv(out / "input.tsv")[0]
        # Records made before that column existed are version 1, as for the logs.
        old = record.get("counting_version", "1")
        if old != version:
            print(
                f"{windows}: made with counting version {old}, now {version}; making it again",
                flush=True,
            )
            make_windows(args.bin, fasta, args.threads, tmp)
            os.replace(tmp, windows)
            # Last: a run stopped before this line makes windows.tsv once more.
            write_input(out, {**record, "counting_version": version})
    else:
        left = sorted(f.name for f in out.glob("count_*.tsv"))
        if left:
            sys.exit(
                f"{out} has {len(left)} count files but no windows.tsv, so what they were "
                "counted from is unknown. Give another --outdir, or delete the folder."
            )
        make_windows(args.bin, fasta, args.threads, tmp)
        home = Path.home()
        shown = (
            f"~/{fasta.relative_to(home)}" if fasta.is_relative_to(home) else str(fasta)
        )
        record = dict(
            database=args.database,
            release=args.release,
            fasta=shown,
            sha256=digest,
            bytes=str(n_bytes),
            counting_version=version,
        )
        write_input(out, record)
        (out / "alphabets.tsv").write_text(
            "alphabet\tn_letters\tclasses\n" + alphabet_lines(all_alphabets)
        )
        download = fasta.parent / "download_record.tsv"
        if download.exists():
            (out / "download_record.tsv").write_text(download.read_text())
        # Last, so that windows.tsv never exists without the record of its input.
        os.replace(tmp, windows)
    if args.windows_only:
        return 0

    for name, n_letters, classes in alphabets:
        target = out / f"count_{name}.tsv"
        why = why_count(out, name, n_letters, args.max_bits, version)
        if why is None:
            print(f"{target} exists, skipping", flush=True)
            continue
        if target.exists():
            print(f"{target}: {why}; counting again", flush=True)
        tmp = target.with_suffix(".tsv.partial")
        t0 = time.time()
        run(
            [
                args.bin,
                "count",
                "--fasta",
                fasta,
                "--alphabet-name",
                name,
                "--classes",
                classes,
                "--windows",
                windows,
                "--max-bits",
                args.max_bits,
                "--threads",
                args.threads,
                "--out",
                tmp,
                "--log",
                out / f"log_{name}.tsv",
            ]
        )
        os.replace(tmp, target)
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
