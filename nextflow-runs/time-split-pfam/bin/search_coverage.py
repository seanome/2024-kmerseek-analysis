"""Validate completed searches against the input FASTA, including zero-hit chunks."""

import gzip
from collections import Counter
from pathlib import Path
import polars as pl


def search_coverage(inputs, stats, transfers, settings, chunk_size):
    if chunk_size <= 0:
        raise ValueError("query chunk size must be positive")
    queries = [
        line[1:].split()[0]
        for line in (inputs / "queries.fasta").read_text().splitlines()
        if line.startswith(">")
    ]
    if not queries or len(queries) != len(set(queries)):
        raise ValueError("FASTA must have nonempty, unique query IDs")
    expected = {
        f"chunk{i // chunk_size + 1:03d}": queries[i : i + chunk_size]
        for i in range(0, len(queries), chunk_size)
    }
    records = []
    for f in sorted(stats.glob("*.stats.tsv")):
        records.extend(pl.read_csv(f, separator="\t", infer_schema_length=0).to_dicts())
    rows = []
    for alphabet, k in settings.select("alphabet", "ksize").iter_rows():
        for arm in ("exact", "extend"):
            got = [
                r
                for r in records
                if r["alphabet"] == alphabet
                and int(r["ksize"]) == int(k)
                and r["arm"] == arm
            ]
            counts = Counter(r["chunk"] for r in got)
            files = {
                f.name.removeprefix(f"{alphabet}.k{k}.{arm}.").removesuffix(
                    ".transfers.tsv.gz"
                )
                for f in transfers.glob(f"{alphabet}.k{k}.{arm}.*.transfers.tsv.gz")
            }
            unscorable = 0
            for chunk in files:
                with gzip.open(
                    transfers / f"{alphabet}.k{k}.{arm}.{chunk}.transfers.tsv.gz", "rt"
                ) as fh:
                    header = set(fh.readline().strip().split("\t"))
                if not {"query", "region_evalue", "region_tfidf"} <= header:
                    unscorable += 1
            observed = set(counts) & files
            missing = set(expected) - observed
            unexpected = (set(counts) | files) - set(expected)
            duplicates = sum(n - 1 for n in counts.values())
            unfitted = sum(r["fitted"] != "yes" for r in got)
            rows.append(
                dict(
                    alphabet=alphabet,
                    ksize=str(k),
                    arm=arm,
                    chunks=len(observed),
                    expected_chunks=len(expected),
                    expected_queries=len(queries),
                    observed_queries=sum(
                        len(expected[c]) for c in observed if c in expected
                    ),
                    missing_chunks=",".join(sorted(missing)),
                    unexpected_chunks=",".join(sorted(unexpected)),
                    duplicate_chunks=duplicates,
                    unfitted_chunks=unfitted,
                    unscorable_chunks=unscorable,
                    complete=not missing
                    and not unexpected
                    and not duplicates
                    and not unscorable,
                )
            )
    return pl.DataFrame(rows)


def comparator_coverage(inputs, directories, chunk_size):
    n = sum(
        line.startswith(">")
        for line in (inputs / "queries.fasta").read_text().splitlines()
    )
    expected = {f"chunk{i // chunk_size + 1:03d}" for i in range(0, n, chunk_size)}
    rows = []
    for tool, directory, suffix in directories:
        observed = {f.name.removesuffix(suffix) for f in directory.glob(f"*{suffix}")}
        rows.append(
            dict(
                tool=tool,
                expected_chunks=len(expected),
                chunks=len(observed),
                complete=observed == expected,
            )
        )
    return pl.DataFrame(rows)


def require_complete(scores, settings):
    comparators = pl.read_csv(Path(scores) / "comparator_coverage.csv")
    if (
        set(comparators["tool"]) != {"MMseqs2", "phmmer", "hmmscan"}
        or not comparators["complete"].all()
    ):
        raise ValueError("Incomplete comparator searches")
    coverage = pl.read_csv(
        Path(scores) / "setting_coverage.csv", schema_overrides={"ksize": pl.String}
    )
    if "complete" not in coverage.columns:
        raise ValueError(
            "Coverage lacks expected chunks; rescore with the current scorer"
        )
    expected = {
        (str(a), str(k), arm)
        for a, k in settings.select("alphabet", "ksize").iter_rows()
        for arm in ("exact", "extend")
    }
    complete = {
        (r["alphabet"], r["ksize"], r["arm"])
        for r in coverage.to_dicts()
        if r["complete"]
    }
    if expected - complete:
        raise ValueError(
            f"Incomplete or unscorable searches: {sorted(expected - complete)}"
        )
