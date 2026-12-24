"""Write change_from_last_release.tsv: what recounting a new UniProt release changed.

Compares the summary and tables in --old (a folder with the last release's
kmer_occupancy.tsv and kmer_occupancy_summary.tsv) with those in --results. One row per
database whose release differs and alphabet: the k values before and after, and the number of
nullpeptides (possible k-mers that never appear) at the first k that has one. The report quotes it.

The committed file compares with main before PR 284, whose column names say nullomer:
    mkdir old_tables
    for f in kmer_occupancy kmer_occupancy_summary; do git show 44a73202:results/kmer_occupancy/$f.tsv | sed '1s/nullomer/nullpeptide/g' > old_tables/$f.tsv; done
    python scripts/kmer_occupancy_change.py --old old_tables
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import read_tsv  # noqa: E402


def read(folder):
    """The release of each database, its summary rows, and its nullpeptides at every k."""
    table = read_tsv(folder / "kmer_occupancy.tsv")
    summary = read_tsv(folder / "kmer_occupancy_summary.tsv")
    for name, rows, column in (
        ("kmer_occupancy.tsv", table, "n_nullpeptides"),
        ("kmer_occupancy_summary.tsv", summary, "k_first_nullpeptide"),
    ):
        if not rows:
            sys.exit(f"{folder / name} has no rows; nothing written")
        if column not in rows[0]:
            sys.exit(
                f"{folder / name} has no column {column}; nothing written. Tables from before "
                "PR 287 say nullomer in their column names: rename them as --help shows."
            )
    return (
        {r["database"]: r["database_release"] for r in table},
        {(r["database"], r["alphabet"]): r for r in summary},
        {(r["database"], r["alphabet"], r["k"]): r["n_nullpeptides"] for r in table},
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--results", type=Path, default=REPO / "results/kmer_occupancy")
    args = p.parse_args(argv)

    old_release, old, old_nullpeptides = read(args.old)
    new_release, new, new_nullpeptides = read(args.results)
    k_columns = [c for c in next(iter(new.values())) if c.startswith("k_")]
    values = [f"{c}_{when}" for c in k_columns for when in ("old", "new")]
    header = ["database", "alphabet", "old_release", "new_release", *values]
    header += ["n_nullpeptides_old", "n_nullpeptides_new"]
    rows = []
    for (db, name), r in new.items():
        if old_release.get(db, new_release[db]) == new_release[db]:
            continue
        before = old.get((db, name))
        if before is None:
            sys.exit(f"{args.old} has no {name} for {db}; nothing written")
        row = [db, name, old_release[db], new_release[db]]
        for c in k_columns:
            row += [before[c], r[c]]
        row.append(
            old_nullpeptides.get((db, name, before["k_first_nullpeptide"]), "NA")
        )
        row.append(new_nullpeptides.get((db, name, r["k_first_nullpeptide"]), "NA"))
        rows.append(row)
    if not rows:
        sys.exit("no database changed its release; nothing written")
    out = args.results / "change_from_last_release.tsv"
    out.write_text("".join("\t".join(r) + "\n" for r in [header, *rows]))
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
