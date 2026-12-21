"""Merge k-mer occupancy counts into tables, add the random-letters model, run checks.

Reads <raw>/<database>/ (one or more --raw folders){input.tsv, windows.tsv, count_<alphabet>.tsv} written by
scripts/kmer_occupancy_run.py and writes to <out>/:

    kmer_occupancy.tsv           one row per (database, alphabet, k)
    kmer_occupancy_summary.tsv   one row per (database, alphabet)
    residue_counts_<db>.tsv      the 20 standard residue counts of each database
    checks.tsv                   checks C3 to C7 (prompt section 9)

Words: occupancy is the share of possible k-mers that appear in the database; nullomers
are possible k-mers that never appear in the database. Every column ending in `_random`
comes from the random-letters model (`kmer_occupancy expected`), not from counting.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import (
    DEFAULT_ALPHABETS,
    DEFAULT_BIN,
    read_alphabets,
)  # noqa: E402

DATABASES = ["human", "swissprot", "uniref50", "uniref90", "uniref100"]
STANDARD = "ACDEFGHIKLMNPQRSTVWY"
C7_SOURCE = (
    "origin/codex/all-alphabet-figure:tables/swissprot_2026_03_residue_counts.csv"
)
COLUMNS = [
    "database",
    "database_release",
    "alphabet",
    "n_letters",
    "k",
    "possible_kmers",
    "n_windows",
    "n_observed",
    "n_nullomers",
    "occupancy",
    "windows_per_possible",
    "expected_observed_random",
    "expected_nullomers_random",
    "expected_occupancy_random",
    "expected_note",
    "stop_reason",
]
SUMMARY_COLUMNS = [
    "database",
    "alphabet",
    "n_letters",
    "k_first_nullomer",
    "k_half_occupancy",
    "k_first_nullomer_random",
    "k_half_occupancy_random",
    "k_max",
    "stop_reason",
    "n_windows_at_k1",
]


def read_tsv(path):
    with open(path) as f:
        lines = [x.rstrip("\n").split("\t") for x in f if not x.startswith("#")]
    return [dict(zip(lines[0], x)) for x in lines[1:]]


def read_windows(path):
    """Return (residue counts dict, n_windows dict k -> int, records)."""
    residues, n_windows, records = {}, {}, None
    for r in read_tsv(path):
        if r["quantity"] == "residue":
            residues[r["key"]] = int(r["value"])
        elif r["quantity"] == "n_windows":
            n_windows[int(r["key"])] = int(r["value"])
        elif r["quantity"] == "records":
            records = int(r["value"])
    assert list(residues) == list(STANDARD), residues.keys()
    return residues, n_windows, records


def letter_shares(classes, residues):
    total = sum(residues.values())
    return [sum(residues[c] for c in group) / total for group in classes.split()]


def expected(binary, shares, k, n_windows):
    out = (
        subprocess.run(
            [
                str(binary),
                "expected",
                "--shares",
                " ".join(repr(f) for f in shares),
                "--k",
                str(k),
                "--n-windows",
                str(n_windows),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.rstrip("\n")
        .split("\t")
    )
    k_out, n_out, obs, null, note = out
    assert int(k_out) == k and int(n_out) == n_windows, out
    if obs == "NA":
        return None, None, note
    return float(obs), float(null), note


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return repr(x)
    return str(x)


def first_k(rows, test):
    for r in rows:
        if test(r):
            return r["k"]
    return None


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--raw",
        type=Path,
        nargs="+",
        default=[REPO / "results/kmer_occupancy/raw"],
        help="folders holding <database>/ results; the first one with a database wins",
    )
    p.add_argument("--out", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    args = p.parse_args(argv)

    alphabets = read_alphabets(args.alphabets_file)
    rows, summary, checks = [], [], []
    residue_by_db = {}

    args.out.mkdir(parents=True, exist_ok=True)
    for db in DATABASES:
        d = next((r / db for r in args.raw if (r / db / "windows.tsv").exists()), None)
        if d is None:
            print(f"{db}: no results yet, skipped", flush=True)
            continue
        release = read_tsv(d / "input.tsv")[0]["release"]
        residues, n_windows, _records = read_windows(d / "windows.tsv")
        residue_by_db[db] = residues
        (args.out / f"residue_counts_{db}.tsv").write_text(
            "residue\tcount\n" + "".join(f"{c}\t{residues[c]}\n" for c in STANDARD)
        )
        for name, a, classes in alphabets:
            path = d / f"count_{name}.tsv"
            if not path.exists():
                print(f"{db}/{name}: no count file, skipped", flush=True)
                continue
            shares = letter_shares(classes, residues)
            db_rows = []
            for c in read_tsv(path):
                k = int(c["k"])
                possible = a**k
                assert int(c["possible_kmers"]) == possible
                nw, obs = int(c["n_windows"]), int(c["n_observed"])
                assert nw == n_windows[k], (db, name, k)
                e_obs, e_null, note = expected(args.bin, shares, k, nw)
                db_rows.append(
                    {
                        "database": db,
                        "database_release": release,
                        "alphabet": name,
                        "n_letters": a,
                        "k": k,
                        "possible_kmers": possible,
                        "n_windows": nw,
                        "n_observed": obs,
                        "n_nullomers": possible - obs,
                        "occupancy": obs / possible,
                        "windows_per_possible": nw / possible,
                        "expected_observed_random": e_obs,
                        "expected_nullomers_random": e_null,
                        "expected_occupancy_random": (
                            None if e_obs is None else e_obs / possible
                        ),
                        "expected_note": note,
                        "stop_reason": c["stop_reason"],
                    }
                )
            rows.extend(db_rows)
            last = db_rows[-1]
            summary.append(
                {
                    "database": db,
                    "alphabet": name,
                    "n_letters": a,
                    "k_first_nullomer": first_k(
                        db_rows, lambda r: r["n_observed"] < r["possible_kmers"]
                    ),
                    "k_half_occupancy": first_k(
                        db_rows, lambda r: r["occupancy"] < 0.5
                    ),
                    "k_first_nullomer_random": first_k(
                        db_rows,
                        lambda r: r["expected_nullomers_random"] is not None
                        and r["expected_nullomers_random"] >= 1,
                    ),
                    "k_half_occupancy_random": first_k(
                        db_rows,
                        lambda r: r["expected_occupancy_random"] is not None
                        and r["expected_occupancy_random"] < 0.5,
                    ),
                    "k_max": last["k"],
                    "stop_reason": last["stop_reason"],
                    "n_windows_at_k1": db_rows[0]["n_windows"],
                }
            )
        print(f"{db}: merged", flush=True)

    with open(args.out / "kmer_occupancy.tsv", "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(fmt(r[c]) for c in COLUMNS) + "\n")
    with open(args.out / "kmer_occupancy_summary.tsv", "w") as f:
        f.write("\t".join(SUMMARY_COLUMNS) + "\n")
        for r in summary:
            f.write("\t".join(fmt(r[c]) for c in SUMMARY_COLUMNS) + "\n")

    # C3: n_observed <= possible and <= n_windows on every row.
    bad = [
        r
        for r in rows
        if r["n_observed"] > r["possible_kmers"] or r["n_observed"] > r["n_windows"]
    ]
    checks.append(
        (
            "C3",
            "all",
            "pass" if not bad else "FAIL",
            f"{len(bad)} of {len(rows)} rows break it",
        )
    )

    # C4: occupancy never rises with k, and n_observed(k+1) <= a * n_observed(k).
    bad = []
    for s in summary:
        rr = [
            r
            for r in rows
            if r["database"] == s["database"] and r["alphabet"] == s["alphabet"]
        ]
        for x, y in zip(rr, rr[1:]):
            if (
                y["occupancy"] > x["occupancy"]
                or y["n_observed"] > x["n_letters"] * x["n_observed"]
            ):
                bad.append((s["database"], s["alphabet"], y["k"]))
    checks.append(
        ("C4", "all", "pass" if not bad else "FAIL", f"{len(bad)} rises: {bad[:5]}")
    )

    # C5: n_windows identical across alphabets for each (database, k).
    by = {}
    for r in rows:
        by.setdefault((r["database"], r["k"]), set()).add(r["n_windows"])
    bad = [key for key, v in by.items() if len(v) > 1]
    checks.append(
        (
            "C5",
            "all",
            "pass" if not bad else "FAIL",
            f"{len(bad)} (database, k) pairs differ",
        )
    )

    # C6: Swiss-Prot protein20 k = 1 observes all 20 residues.
    c6 = [
        r
        for r in rows
        if r["database"] == "swissprot" and r["alphabet"] == "protein20" and r["k"] == 1
    ]
    if c6:
        checks.append(
            (
                "C6",
                "swissprot",
                "pass" if c6[0]["n_observed"] == 20 else "FAIL",
                f"n_observed = {c6[0]['n_observed']}",
            )
        )

    # C7: Swiss-Prot 2026_03 residue counts equal PR 248's table.
    if "swissprot" in residue_by_db:
        try:
            txt = subprocess.run(
                ["git", "show", C7_SOURCE],
                capture_output=True,
                text=True,
                check=True,
                cwd=REPO,
            ).stdout
            ref = {
                line.split(",")[0]: int(line.split(",")[1])
                for line in txt.strip().splitlines()[1:]
            }
            diff = {
                c: residue_by_db["swissprot"][c] - ref[c]
                for c in STANDARD
                if residue_by_db["swissprot"][c] != ref.get(c)
            }
            checks.append(
                (
                    "C7",
                    "swissprot",
                    "pass" if not diff else "FAIL",
                    f"20 counts vs {C7_SOURCE}; differences: {diff or 'none'}",
                )
            )
        except subprocess.CalledProcessError as e:
            checks.append(
                (
                    "C7",
                    "swissprot",
                    "not run",
                    f"could not read {C7_SOURCE}: {e.stderr.strip()}",
                )
            )

    with open(args.out / "checks.tsv", "w") as f:
        f.write("check\tdatabase\tstatus\tdetail\n")
        for c in checks:
            f.write("\t".join(c) + "\n")
    for c in checks:
        print("\t".join(c))
    return 1 if any(c[2] == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
