#!/usr/bin/env python3
"""Summarize predetermined midpoint settings; no setting selection by outcome."""

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import polars as pl

CLADES = ("Arthropoda", "Cnidaria", "Mollusca")
THRESHOLDS = (0.01, 1.0, 10.0)


def aggregate(hits, truth):
    return (
        hits.with_columns(pl.col("target").is_in(list(truth)).alias("toxin"))
        .group_by("query_id")
        .agg(
            pl.len().alias("n_regions"),
            pl.col("evalue").is_finite().sum().alias("n_finite"),
            pl.col("evalue")
            .filter(pl.col("evalue").is_finite() & (pl.col("evalue") >= 0))
            .min()
            .alias("best_e"),
            pl.col("evalue")
            .filter(
                pl.col("toxin") & pl.col("evalue").is_finite() & (pl.col("evalue") >= 0)
            )
            .min()
            .alias("toxin_e"),
            pl.col("evalue")
            .filter(
                ~pl.col("toxin")
                & pl.col("evalue").is_finite()
                & (pl.col("evalue") >= 0)
            )
            .min()
            .alias("other_e"),
        )
        .collect(engine="streaming")
    )


def merge_counts(frames):
    return (
        pl.concat(frames)
        .group_by("query_id")
        .agg(
            pl.col("n_regions").sum(),
            pl.col("n_finite").sum(),
            pl.col("best_e").min(),
            pl.col("toxin_e").min(),
            pl.col("other_e").min(),
        )
    )


def hit_summary(path, truth, phmmer=False, batched=False):
    if not path.stat().st_size:
        return pl.DataFrame(
            schema={
                "query_id": pl.String,
                "n_regions": pl.UInt32,
                "n_finite": pl.UInt32,
                "best_e": pl.Float64,
                "toxin_e": pl.Float64,
                "other_e": pl.Float64,
            }
        )
    if phmmer:
        rows = []
        with path.open() as handle:
            for line in handle:
                if line.startswith("#") or not line.strip():
                    continue
                fields = line.split()
                rows.append((fields[2], fields[0].split("|")[1], float(fields[4])))
        hits = pl.DataFrame(
            rows, schema=["query_id", "target", "evalue"], orient="row"
        ).lazy()
    elif batched:
        reader = pl.read_csv_batched(
            path,
            columns=["query_name", "target_name", "region_evalue"],
            schema_overrides={
                "query_name": pl.String,
                "target_name": pl.String,
                "region_evalue": pl.Float64,
            },
            batch_size=50_000,
            low_memory=True,
            n_threads=4,
        )
        total = None
        while True:
            batches = reader.next_batches(1)
            if not batches:
                break
            hits = (
                batches[0]
                .lazy()
                .select(
                    pl.col("query_name").alias("query_id"),
                    pl.col("target_name").str.split("|").list.get(1).alias("target"),
                    pl.col("region_evalue").alias("evalue"),
                )
            )
            part = aggregate(hits, truth)
            total = part if total is None else merge_counts([total, part])
        if total is None:
            raise ValueError("Nonempty CSV has no records: " + str(path))
        return total
    else:
        hits = pl.scan_csv(path, infer_schema_length=10000).select(
            pl.col("query_name").alias("query_id"),
            pl.col("target_name").str.split("|").list.get(1).alias("target"),
            pl.col("region_evalue").cast(pl.Float64).alias("evalue"),
        )
    return aggregate(hits, truth)


def summarize(run, queries, out, selection="midpoints", files=None):
    out.mkdir(parents=True, exist_ok=False)
    settings = list(csv.DictReader((run / "settings.csv").open()))
    qs = pl.read_csv(queries)
    refs = {}
    for trace in sorted(run.glob("*.trace.txt")):
        for row in csv.DictReader(trace.open(), delimiter="\t"):
            if row["process"] == "heldOutReference" and row["status"] in (
                "COMPLETED",
                "CACHED",
            ):
                clade = row["tag"].split("=")[1]
                prefix, suffix = row["hash"].split("/")
                directory = next((run / "work" / prefix).glob(suffix + "*"))
                refs[clade] = set((directory / "truth.txt").read_text().splitlines())
    results = []
    provenance = []
    per_query = []
    selected = []
    for alphabet in list(dict.fromkeys(r["alphabet"] for r in settings)) + ["phmmer"]:
        ks = [int(r["ksize"]) for r in settings if r["alphabet"] == alphabet]
        chosen = (
            sorted(set(ks))
            if selection == "all"
            else [(min(ks) + max(ks)) // 2] if ks else []
        )
        selected.extend((alphabet, k) for k in chosen or [0])
    allowed = set(files.read_text().splitlines()) if files else None
    # Freeze file availability before scanning, rather than adding newly published files.
    available = {
        p.name
        for sub in ("kmerseek", "phmmer")
        for p in (run / "results" / sub).glob("*")
        if p.is_file()
    }
    missing = []
    for alphabet, k in selected:
        for clade in CLADES:
            phmmer = alphabet == "phmmer"
            filename = (
                "phylum.%s.phmmer.tbl" % clade
                if phmmer
                else "phylum.%s.%s.k%s.hits.csv" % (clade, alphabet, k)
            )
            if allowed is not None and filename not in allowed:
                continue
            path = run / "results" / ("phmmer" if phmmer else "kmerseek") / filename
            if filename not in available:
                if selection == "midpoints":
                    raise ValueError("Selected completed output missing: " + str(path))
                missing.append(filename)
                continue
            before = path.stat()
            counts = hit_summary(path, refs[clade], phmmer, batched=selection == "all")
            cohort = qs.filter(pl.col("phylum") == clade).select(
                "query_id", "peptide_length"
            )
            if set(counts["query_id"]) - set(cohort["query_id"]):
                raise ValueError("Unknown query IDs")
            counts = cohort.join(counts, on="query_id", how="left").with_columns(
                pl.lit(alphabet).alias("alphabet"),
                pl.lit(k).alias("ksize"),
                pl.lit(clade).alias("clade"),
            )
            per_query.append(counts)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ValueError("Input changed during scan")
            provenance.append(
                dict(file=str(path), bytes=before.st_size, mtime_ns=before.st_mtime_ns)
            )
            for threshold in THRESHOLDS:
                below = lambda col: int(
                    (counts[col] <= threshold).fill_null(False).sum()
                )
                results.append(
                    dict(
                        alphabet=alphabet,
                        ksize=k,
                        clade=clade,
                        evalue=threshold,
                        n_queries=cohort.height,
                        n_length_eligible=int((cohort["peptide_length"] >= k).sum()),
                        n_any_hit=below("best_e"),
                        n_toxin_hit=below("toxin_e"),
                        n_other_hit=below("other_e"),
                        n_with_rows=int(counts["n_regions"].is_not_null().sum()),
                        n_with_finite=int(
                            (counts["n_finite"] > 0).fill_null(False).sum()
                        ),
                    )
                )
            print(
                filename,
                "queries with toxin E<=10:",
                below("toxin_e"),
                "/",
                cohort.height,
                flush=True,
            )
    prefix = "swissprot_all_k" if selection == "all" else "swissprot_midpoint"
    pl.DataFrame(results).write_csv(out / (prefix + "_summary.csv"))
    pl.concat(per_query, how="diagonal_relaxed").write_parquet(
        out / (prefix + "_per_query.parquet")
    )
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                run=str(run),
                selection=selection,
                missing=missing,
                inputs=provenance,
                queries_sha256=hashlib.sha256(queries.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", choices=("midpoints", "all"), default="midpoints")
    p.add_argument("--files", type=Path, help="Manifest of input basenames for a batch")
    a = p.parse_args()
    summarize(a.run, a.queries, a.out, a.selection, a.files)
