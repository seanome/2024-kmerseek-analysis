"""Merge k-mer occupancy counts into tables, add the random-letters model, run checks.

Reads input.tsv, windows.tsv and count_<alphabet>.tsv in <raw>/<database>/, written by
scripts/kmer_occupancy_run.py, and writes to <out>/ (--raw can name several folders):

    kmer_occupancy.tsv           one row per (database, alphabet, k)
    kmer_occupancy_summary.tsv   one row per (database, alphabet)
    residue_counts_<db>.tsv      the 20 standard residue counts of each database
    checks.tsv                   checks C3 to C10, described in CHECKS below

Nothing is written when a check fails, when no database is found, or when the tables in <out>
would lose a database, an alphabet, or k values because of a smaller memory limit (pass
--drop-missing to allow that last one). Databases of different releases fail check C10; pass
--allow-mixed-releases to write their tables anyway.

Words: occupancy is the share of possible k-mers that appear in the database; nullpeptides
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
    DATABASES,
    count_problem,
    counting_version,
    logged_version,
    read_alphabets,
    read_tsv,
)  # noqa: E402

STANDARD = "ACDEFGHIKLMNPQRSTVWY"
# What each check tests, in words. The report prints these.
CHECKS = {
    "C3": "n_observed is at most the number of possible k-mers and at most n_windows, in "
    "every row",
    "C4": "As k grows, occupancy never rises, and n_observed never grows by more than a "
    "factor of the number of letters",
    "C5": "Each count run found the same n_windows as `windows.tsv`, at every k",
    "C6": "protein20 at k = 1 observes all 20 amino acids",
    "C7": "The 20 residue counts equal a table made separately with seqkit",
    "C8": "Every merged database has a finished count, with its log, for every alphabet",
    "C9": "Every count was made with the residue groups used here, under the counter's present "
    "counting rules",
    "C10": "All merged databases have the same release label, as typed in when they were counted",
}
# Swiss-Prot 2026_04 residue counts made with seqkit 2.8.2 on 2026-12-23:
# `seqkit fx2tab -n -i -C A -C C ... -C Y uniprot_sprot.fasta.gz`, each column summed.
C7_RELEASE = "2026_04"
C7_SOURCE = "results/kmer_occupancy/reference/swissprot_2026_04_residue_counts.csv"
COLUMNS = [
    "database",
    "database_release",
    "alphabet",
    "n_letters",
    "k",
    "possible_kmers",
    "n_windows",
    "n_observed",
    "n_nullpeptides",
    "occupancy",
    "windows_per_possible",
    "expected_observed_random",
    "expected_nullpeptides_random",
    "expected_occupancy_random",
    "expected_note",
    "stop_reason",
]
SUMMARY_COLUMNS = [
    "database",
    "alphabet",
    "n_letters",
    "k_first_nullpeptide",
    "k_half_occupancy",
    "k_first_nullpeptide_random",
    "k_half_occupancy_random",
    "k_max",
    "stop_reason",
    "n_windows_at_k1",
]


def find_folder(raw_folders, db, names):
    """The first <raw>/<db> folder with a finished count for every alphabet in `names`. If
    none has them all, the first one with a windows.tsv. None if there is no such folder.
    """
    found = [r / db for r in raw_folders if (r / db / "windows.tsv").exists()]
    for folder in found:
        if not any(count_problem(folder, name) for name in names):
            if folder != found[0]:
                print(f"{db}: {found[0]} is not finished, so {folder} is used")
            return folder
    return found[0] if found else None


def other_rules(folder, alphabets, version):
    """Alphabets in `folder` counted with other residue groups or counting rules."""
    record = folder / "alphabets.tsv"
    if not record.exists():
        return [f"no alphabets.tsv in {folder}"]
    groups = {name: classes for name, _n, classes in read_alphabets(record)}
    bad = []
    for name, _n, classes in alphabets:
        if count_problem(folder, name):
            continue  # C8 reports it
        if groups.get(name) != classes:
            bad.append(f"{name} in {folder} has groups {groups.get(name)}")
        old = logged_version(folder, name)
        if old != version:
            bad.append(f"{name} in {folder} has counting version {old}, not {version}")
    return bad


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
            stdout=subprocess.PIPE,  # the counter's error messages stay visible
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
        help="folders holding <database>/ results; the first one with every count wins",
    )
    p.add_argument("--out", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    p.add_argument(
        "--drop-missing",
        action="store_true",
        help="allow the new tables to lack databases, alphabets or k values that the tables in "
        "--out have",
    )
    p.add_argument(
        "--allow-mixed-releases",
        action="store_true",
        help="write the tables even when the databases are from different releases",
    )
    args = p.parse_args(argv)

    alphabets = read_alphabets(args.alphabets_file)
    rows, summary, checks = [], [], []
    residue_by_db, release_by_db = {}, {}
    no_count, other_windows, other = [], [], []
    names = [a[0] for a in alphabets]
    version = counting_version(args.bin)

    for db in DATABASES:
        d = find_folder(args.raw, db, names)
        if d is None:
            print(f"{db}: no results yet, skipped", flush=True)
            continue
        if not (d / "input.tsv").exists():
            sys.exit(
                f"{d} has no input.tsv, so its release is unknown; nothing written"
            )
        release = read_tsv(d / "input.tsv")[0]["release"]
        residues, n_windows, _records = read_windows(d / "windows.tsv")
        residue_by_db[db] = residues
        release_by_db[db] = release
        other += other_rules(d, alphabets, version)
        for name, a, classes in alphabets:
            path = d / f"count_{name}.tsv"
            problem = count_problem(d, name)
            if problem:
                no_count.append(f"{name} in {d} ({problem})")
                continue
            shares = letter_shares(classes, residues)
            db_rows = []
            for c in read_tsv(path):
                k = int(c["k"])
                possible = a**k
                assert int(c["possible_kmers"]) == possible, (path, k)
                nw, obs = int(c["n_windows"]), int(c["n_observed"])
                if nw != n_windows.get(k):
                    other_windows.append((db, name, k))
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
                        "n_nullpeptides": possible - obs,
                        "occupancy": obs / possible,
                        "windows_per_possible": nw / possible,
                        "expected_observed_random": e_obs,
                        "expected_nullpeptides_random": e_null,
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
                    "k_first_nullpeptide": first_k(
                        db_rows, lambda r: r["n_observed"] < r["possible_kmers"]
                    ),
                    "k_half_occupancy": first_k(
                        db_rows, lambda r: r["occupancy"] < 0.5
                    ),
                    "k_first_nullpeptide_random": first_k(
                        db_rows,
                        lambda r: r["expected_nullpeptides_random"] is not None
                        and r["expected_nullpeptides_random"] >= 1,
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
        print(f"{db}: read from {d}", flush=True)

    if not rows:
        sys.exit(
            f"no counts found under {', '.join(str(r) for r in args.raw)}; nothing written"
        )
    old = args.out / "kmer_occupancy_summary.tsv"
    if old.exists() and not args.drop_missing:
        lost = {r["database"] for r in read_tsv(old)} - set(release_by_db)
        if lost:
            sys.exit(
                f"{old} has {', '.join(sorted(lost))}, which --raw does not. Nothing "
                "written. Add their folder to --raw, or pass --drop-missing."
            )
        gone = {r["alphabet"] for r in read_tsv(old)} - set(names)
        if gone:
            sys.exit(
                f"{old} has {', '.join(sorted(gone))}, which {args.alphabets_file} does not. "
                "Nothing written. Pass --drop-missing to allow it."
            )
        k_max = {(r["database"], r["alphabet"]): int(r["k_max"]) for r in read_tsv(old)}
        shorter = [
            f"{s['alphabet']} in {s['database']}"
            for s in summary
            if s["stop_reason"] == "memory_limit"
            and s["k_max"] < k_max.get((s["database"], s["alphabet"]), 0)
        ]
        if shorter:
            sys.exit(
                f"the memory limit stopped these counts at a smaller k than {old} has: "
                f"{', '.join(shorter)}. Nothing written. Count them with a larger --max-bits, "
                "or pass --drop-missing."
            )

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

    # C5: every count run found the n_windows that windows.tsv has.
    checks.append(
        (
            "C5",
            "all",
            "pass" if not other_windows else "FAIL",
            f"{len(other_windows)} of {len(rows)} rows differ from windows.tsv"
            + (f": {other_windows[:5]}" if other_windows else ""),
        )
    )

    # C6: Swiss-Prot protein20 k = 1 observes all 20 residues.
    c6 = [
        r
        for r in rows
        if r["database"] == "swissprot" and r["alphabet"] == "protein20" and r["k"] == 1
    ]
    if c6:
        status = "pass" if c6[0]["n_observed"] == 20 else "FAIL"
        checks.append(
            ("C6", "swissprot", status, f"n_observed = {c6[0]['n_observed']}")
        )
    else:
        checks.append(("C6", "swissprot", "not run", "no Swiss-Prot protein20 count"))

    # C7: Swiss-Prot residue counts equal the seqkit table of the same release.
    if "swissprot" not in release_by_db:
        checks.append(("C7", "swissprot", "not run", "Swiss-Prot was not merged"))
    elif release_by_db["swissprot"] != C7_RELEASE:
        detail = f"{C7_SOURCE} is for {C7_RELEASE}, not {release_by_db['swissprot']}"
        checks.append(("C7", "swissprot", "not run", detail))
    else:
        lines = (REPO / C7_SOURCE).read_text().split()[1:]
        ref = {x.split(",")[0]: int(x.split(",")[1]) for x in lines}
        got = residue_by_db["swissprot"]
        diff = {c: (got[c], ref.get(c)) for c in STANDARD if got[c] != ref.get(c)}
        checks.append(
            (
                "C7",
                "swissprot",
                "pass" if not diff else "FAIL",
                f"20 counts vs {C7_SOURCE}; differences: {diff or 'none'}",
            )
        )

    # C8: every merged database has a finished count for every alphabet.
    n_all = len(alphabets) * len(release_by_db)
    checks.append(
        (
            "C8",
            "all",
            "pass" if not no_count else "FAIL",
            f"{n_all - len(no_count)} of {n_all} counts found"
            + (f"; not usable: {', '.join(no_count)}" if no_count else ""),
        )
    )

    # C9: same residue groups and counting rules.
    checks.append(
        (
            "C9",
            "all",
            "pass" if not other else "FAIL",
            f"{len(other)} differ" + (f": {'; '.join(other[:5])}" if other else ""),
        )
    )

    # C10: one release for all databases.
    releases = sorted(set(release_by_db.values()))
    detail = ", ".join(f"{db} {r}" for db, r in release_by_db.items())
    if len(releases) == 1:
        status, detail = "pass", releases[0]
    elif args.allow_mixed_releases:
        status = "mixed, allowed"
    else:
        status = "FAIL"
        detail += "; --allow-mixed-releases writes the tables anyway"
    checks.append(("C10", "all", status, detail))

    for c in checks:
        print("\t".join(c))
    if any(c[2] == "FAIL" for c in checks):
        print(f"a check failed; {args.out} was not changed", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "kmer_occupancy.tsv", "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(fmt(r[c]) for c in COLUMNS) + "\n")
    with open(args.out / "kmer_occupancy_summary.tsv", "w") as f:
        f.write("\t".join(SUMMARY_COLUMNS) + "\n")
        for r in summary:
            f.write("\t".join(fmt(r[c]) for c in SUMMARY_COLUMNS) + "\n")
    for db, residues in residue_by_db.items():
        (args.out / f"residue_counts_{db}.tsv").write_text(
            "residue\tcount\n" + "".join(f"{c}\t{residues[c]}\n" for c in STANDARD)
        )
    if args.drop_missing:
        for db in set(DATABASES) - set(residue_by_db):
            stale = args.out / f"residue_counts_{db}.tsv"
            if stale.exists():
                stale.unlink()
    with open(args.out / "checks.tsv", "w") as f:
        f.write("check\tdatabase\tstatus\tdetail\n")
        for c in checks:
            f.write("\t".join(c) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
