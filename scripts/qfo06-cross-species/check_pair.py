"""Validate pilot searches, sequence identities and scoring denominators on a compute node."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import polars as pl
import pyarrow.parquet as pq

SETTINGS = {"protein20": 7, "dayhoff6": 11}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fasta_lengths(path):
    lengths, name = {}, None
    for line in path.open():
        if line.startswith(">"):
            label = line[1:].split()[0]
            name = label.split("|")[1] if "|" in label else label
            if name in lengths:
                raise ValueError(f"Duplicate accession {name} in {path}")
            lengths[name] = 0
        elif name:
            lengths[name] += len(line.strip())
    assert lengths and all(lengths.values()), "Empty FASTA or sequence"
    return lengths


def check_regions(path, query_lengths, target_lengths):
    columns = ["query_name", "target_name", "region_start", "region_end", "target_start", "target_end"]
    parquet = pq.ParquetFile(path)  # Reject zero-byte/corrupt files, including corrupt footers.
    assert set(columns) <= set(parquet.schema_arrow.names), "Missing region columns"
    n = 0
    q = pl.DataFrame({"qacc": list(query_lengths), "qlen": list(query_lengths.values())})
    t = pl.DataFrame({"tacc": list(target_lengths), "tlen": list(target_lengths.values())})
    for batch in parquet.iter_batches(batch_size=65536, columns=columns):
        frame = pl.from_arrow(batch)
        assert not any(frame.null_count().row(0)), "Null region identity or coordinates"
        frame = frame.with_columns([
            pl.col(col).str.split("|").list.get(1, null_on_oob=True)
            .fill_null(pl.col(col).str.split(" ").list.first()).alias(acc)
            for col, acc in (("query_name", "qacc"), ("target_name", "tacc"))
        ]).join(q, on="qacc", how="left").join(t, on="tacc", how="left")
        assert frame["qlen"].null_count() == frame["tlen"].null_count() == 0, "Region accession belongs to the wrong proteome"
        bad = frame.filter((pl.col("region_start") < 0) | (pl.col("target_start") < 0)
            | (pl.col("region_end") <= pl.col("region_start"))
            | (pl.col("target_end") <= pl.col("target_start"))
            | (pl.col("region_end") > pl.col("qlen")) | (pl.col("target_end") > pl.col("tlen")))
        assert bad.is_empty(), "Region coordinates outside the intended proteins"
        n += frame.height
    return n  # Zero-hit queries are allowed; hits need not cover every query.


def validate(launch, query, target, data, registry, settings=None, unscored=False, discard_calls=False):
    settings = list(SETTINGS.items()) if settings is None else [tuple(s) for s in settings]
    assert settings and len(set(settings)) == len(settings), "Empty or duplicate settings"
    marker = launch / "validation.json"
    marker.unlink(missing_ok=True)
    assert query != target
    species = {r["label"]: r for r in csv.DictReader(registry.open(), delimiter="\t")}
    def fasta(sp):
        r = species[sp]
        return data / "qfo" / r["subdir"] / f"{r['proteome']}_{r['taxon']}.fasta"
    qpath, tpath = fasta(query), fasta(target)
    qlengths, tlengths = fasta_lengths(qpath), fasta_lengths(tpath)
    result = launch / "results"
    provenance = json.loads((result / "cross-species-inputs.json").read_text())
    assert provenance["query_species"] == query
    assert provenance["query_sha256"] == sha256(qpath)
    def annotation_hash(species):
        path = data / "annotations" / f"{species}_pfam_domains.parquet"
        return sha256(path) if path.is_file() else None
    assert provenance["query_truth_sha256"] == annotation_hash(query)
    target_provenance = next(p for p in provenance["targets"] if p["species"] == target)
    assert target_provenance["fasta_sha256"] == sha256(tpath)
    assert target_provenance["truth_sha256"] == annotation_hash(target)
    missing_truth = [sp for sp in (query, target) if annotation_hash(sp) is None]
    assert bool(missing_truth) == unscored, "Scoring mode does not match available truth"
    traces = sorted(launch.glob("*.trace.txt"), key=lambda p: p.stat().st_mtime_ns)
    assert traces, "No Nextflow trace"
    rows = list(csv.DictReader(traces[-1].open(), delimiter="\t"))
    assert (rows or unscored) and all(r["status"] in ("COMPLETED", "CACHED") and r["exit"] == "0" for r in rows), "Incomplete/failed tasks"
    # storeDir skips produce no trace row on a later successful resume. Require
    # successful search evidence in this launch's trace history as well as checking
    # every retained output below; never infer success from a missing task alone.
    search_evidence = {}
    for trace in traces:
        for row in csv.DictReader(trace.open(), delimiter="\t"):
            if row["process"].rsplit(":", 1)[-1] == "kmerseekSearch":
                search_evidence[row["tag"]] = row
    searches = list(search_evidence.values())
    assert all(r["status"] in ("COMPLETED", "CACHED") and r["exit"] == "0" for r in searches)
    expected_tags = {f"{target}_{a}_k{k}_lcfalse" for a, k in settings}
    assert len(searches) == len(settings) and {r["tag"] for r in searches} == expected_tags, "Missing or unexpected search tasks"
    assert sum(r["process"].rsplit(":", 1)[-1] == "aggregateMetrics" for r in rows) == (0 if unscored else 1)
    counts = {}
    for alphabet, k in settings:
        stem = f"{query}_vs_{target}.{alphabet}.k{k}.lcfalse"
        region = result / "kmerseek" / f"{stem}.regions.parquet"
        timing = [json.loads(line) for line in (result / "kmerseek" / f"{stem}.timings.jsonl").read_text().splitlines()]
        search_times = [r for r in timing if r["process"] == "kmerseekSearch"]
        assert len(search_times) == 1
        timer = search_times[0]
        assert timer["tag"] == f"{target}_{alphabet}_k{k}_lcfalse"
        assert timer["n_queries_all"] == len(qlengths), "Search used an incomplete query FASTA"
        assert timer["extension_fit_refused"] is False, "Requested extension was not executed"
        counts[f"{alphabet}:k{k}"] = check_regions(region, qlengths, tlengths)
    assert len(list((result / "kmerseek").glob("*.regions.parquet"))) == len(settings)
    if unscored:
        assert provenance.get("scoring_status") == "missing_truth"
        assert not (result / "all_domain_metrics.parquet").exists(), "Unscored pair contains metrics"
        unavailable = [dict(query=query, target=target, alphabet=a, k=k,
            scoring_status="missing_truth", missing_truth=missing_truth,
            n_queries_all=len(qlengths), fmax=None, n_truth_instances=None)
            for a, k in settings]
        (result / "scoring-unavailable.json").write_text(json.dumps(unavailable, indent=2) + "\n")
        return save_report(launch, query, target, len(qlengths), counts, settings, 0, "missing_truth", traces)
    summary = json.loads((result / "truth/truth_summary.json").read_text())
    assert summary["query_species"] == query
    truth = summary[f"{query}_truth"]
    target_truth = summary[target]
    assert truth["n_domain_instances"] > 0 and target_truth["n_domain_instances"] > 0
    truth_table = pl.read_parquet(result / "truth/human_domain_truth.parquet")
    target_table = pl.read_parquet(result / "truth" / f"{target}_domain_map.parquet")
    assert truth_table.height == truth["n_domain_instances"]
    assert target_table.height == target_truth["n_domain_instances"]
    assert set(truth_table["accession"]) <= set(qlengths)
    assert set(target_table["accession"]) <= set(tlengths)
    metrics = pl.read_parquet(result / "all_domain_metrics.parquet")
    assert set(metrics["query_species"]) == {query} and set(metrics["species"]) == {target}
    assert set(metrics["tool"]) == {"kmerseek"} and set(metrics["truth_set"]) == {"pfam"}
    assert metrics["species_mya"].null_count() == metrics.height
    headline = metrics.filter(pl.col("stratum_axis") == "all")
    variants = {f"{a}_k{k}_lcFalse" for a, k in settings}
    expected = set(itertools.product(variants, ("all", "selection", "heldout"), (False, True)))
    actual = list(headline.select("variant", "split", "dedup_transfers").iter_rows())
    assert len(actual) == len(expected) and set(actual) == expected, "Incomplete or duplicate scoring combinations"
    for row in headline.iter_rows(named=True):
        expected_n = truth["n_domain_instances"] if row["split"] == "all" else truth["splits"][row["split"]]["n_instances"]
        assert row["n_truth_instances"] == expected_n
        assert row["n_target_map_instances"] == target_truth["n_domain_instances"]
    validate_curves(result, query, target, settings)
    return save_report(launch, query, target, len(qlengths), counts, settings, metrics.height, "scored", traces, discard_calls)



def validate_curves(result, query, target, settings):
    required = {'query_species','species','tool','truth_set','variant','dedup_transfers','split',
        'score_threshold','n_calls','precision','recall_reachable','f1'}
    frames, paths = [], []
    for alphabet, k in settings:
        variant = f"{alphabet}_k{k}_lcFalse"
        for dedup in (False, True):
            suffix = '.dedup' if dedup else ''
            path = result / 'curves' / f'pfam.kmerseek.{variant}.{target}{suffix}.curve.parquet'
            frame = pl.read_parquet(path)
            assert required <= set(frame.columns), f'Incomplete curve schema: {path}'
            # Empty curves are valid when no calls passed the scoring filters.
            if not frame.is_empty():
                for column, value in dict(query_species=query,species=target,tool='kmerseek',
                        truth_set='pfam',variant=variant,dedup_transfers=dedup).items():
                    assert set(frame[column]) == {value}, f'Wrong curve identity: {path}'
                assert set(frame['split']) <= {'all','selection','heldout'}
            frames.append(frame);paths.append(path)
    assert set((result/'curves').glob('*.curve.parquet')) == set(paths)
    expected = pl.concat(frames, how='diagonal_relaxed')
    aggregate = pl.read_parquet(result/'all_domain_curves.parquet')
    assert set(aggregate.columns) == set(expected.columns), 'Aggregate curve schema differs'
    columns = sorted(expected.columns)
    assert aggregate.select(columns).sort(columns).equals(expected.select(columns).sort(columns)), 'Incomplete or changed aggregate curves'


def save_report(launch, query, target, n_queries, counts, settings, metric_rows, scoring_status, traces, discard_calls=False):
    result = launch / "results"
    call_paths = sorted((result / "calls").glob("*.calls.parquet")) if discard_calls else []
    call_rows = {str(p.relative_to(launch)): pq.ParquetFile(p).metadata.num_rows for p in call_paths}
    report = dict(query=query, target=target, searched_queries=n_queries, region_rows=counts,
        search_arms=len(settings), metric_rows=metric_rows, scoring_status=scoring_status, passed=True, validator_version=2,
        trace_sha256=sha256(traces[-1]), trace_history_sha256={p.name: sha256(p) for p in traces}, provenance_sha256=sha256(result / "cross-species-inputs.json"),
        validation_job_id=os.environ.get("SLURM_JOB_ID"),
        retained_sha256={str(p.relative_to(launch)): sha256(p) for p in sorted(result.rglob("*"))
            if p.is_file() and not p.name.endswith(".regions.parquet") and p not in call_paths},
        call_intermediates=call_rows,
        regions=[str(p.relative_to(launch)) for p in sorted((result / "kmerseek").glob("*.regions.parquet"))])
    (launch / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("launch", type=Path)
    p.add_argument("query")
    p.add_argument("target")
    p.add_argument("--data", type=Path, default=Path(os.environ.get("SCRATCH", "/missing")) / "2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data")
    p.add_argument("--registry", type=Path, default=Path(__file__).resolve().parents[2] / "nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv")
    p.add_argument("--settings-json", type=Path)
    p.add_argument("--unscored", action="store_true")
    p.add_argument("--discard-call-intermediates", action="store_true")
    a = p.parse_args()
    validate(a.launch, a.query, a.target, a.data, a.registry,
        json.loads(a.settings_json.read_text()) if a.settings_json else None, a.unscored, a.discard_call_intermediates)


if __name__ == "__main__":
    main()
