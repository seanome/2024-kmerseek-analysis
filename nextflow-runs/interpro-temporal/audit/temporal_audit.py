#!/usr/bin/env python3
"""Offline audit of normalized evidence. No scheduler or network side effects."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

METHODS = ("ips6_pfam", "ips6_suite", "hmmscan", "mmseqs2", "diamond", "kmerseek")
SCHEMA = ("experiment tool tool_version setting query_set target_db target_db_version "
          "target_mya_to_human stratum_axis stratum_bin metric value n_instances "
          "truth_source truth_version dedup_or_raw source_path source_commit").split()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def unique(items):
    check(len(set(items)) == len(items), "duplicate IDs")
    return set(items)


def clade(data):
    """Audit direct lineage paths after resolving taxonomic aliases."""
    def resolve(taxon):
        seen = set()
        while taxon in data["aliases"]:
            check(taxon not in seen, "taxonomic alias cycle")
            seen.add(taxon)
            taxon = data["aliases"][taxon]
        check(isinstance(taxon, str) and taxon.isdigit() and int(taxon) > 0, "bad taxid")
        return taxon

    forbidden = resolve(data["exclude"])
    queries = set(data["queries"].values())
    check(queries and len(queries) == len(data["queries"]), "empty or duplicate queries")
    cleaned = unique(data["cleaned"])
    unique([r["id"] for r in data["references"]])
    qc, before, after = [], Counter(), Counter()
    for r in data["references"]:
        lineage = r["lineage"]
        reason = "keep"
        if not lineage or not r["resolved"]:
            reason = "unknown"
        elif forbidden in {resolve(t) for t in lineage}:
            reason = "excluded"
        elif r["hash"] in queries:
            reason = "query_duplicate"
        before.update(unique(r["families"]))
        if reason == "keep":
            after.update(r["families"])
        qc.append(dict(id=r["id"], reason=reason))
    expected = {r["id"] for r in qc if r["reason"] == "keep"}
    check(expected == cleaned, "reference leakage or unrecorded attrition")
    fingerprint = digest(sorted((r["id"], r["hash"]) for r in data["references"]
                                if r["id"] in expected))
    check(fingerprint == data["index_reference_sha256"], "stale index")
    support = [dict(family=f, before=before[f], after=after[f], lost=not after[f])
               for f in sorted(before)]
    return {"lineage_qc": qc, "family_support": support}


def seconds(value):
    if isinstance(value, str):
        match = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", value)
        check(match, "expected Slurm [D-]HH:MM:SS")
        day, hour, minute, sec = match.groups()
        value = int(day or 0)*86400 + int(hour)*3600 + int(minute)*60 + float(sec)
    check(type(value) in (int, float) and math.isfinite(value) and value >= 0, "bad time")
    return value


def memory(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?)(i?B)?", value)
    check(match, "bad memory units")
    amount, prefix, tail = match.groups()
    return int(float(amount) * (1000 if tail == "B" else 1024) ** " KMGT".find(prefix))


def cost(data):
    queries = sorted(data["queries"].items())
    check(queries and all(type(n) is int and n > 0 for _, n in queries), "invalid lengths")
    sizes = sorted({min(n, len(queries)) for n in (1, 100, 1000, 10000)})
    groups, calls, trials = defaultdict(list), {}, set()
    rows, summary, additions = [], [], []
    by_trial = {}
    seen = set()
    for run in data["runs"]:
        n, method, rep = run["n"], run["method"], run["rep"]
        key = n, method, rep
        check(n in sizes and method in METHODS and rep in (1, 2, 3), "unexpected trial")
        check(key not in trials and run["job"] not in seen, "duplicate parent allocation")
        trials.add(key)
        seen.add(run["job"])
        ids = [q for q, _ in queries[:n]]
        check(run["query_hash"] == digest(ids), "wrong query prefix")
        check(run["protocol_hash"] == data["protocol_hash"], "different protocol")
        row = dict(n=n, method=method, rep=rep, job=run["job"],
                   position=1+(METHODS.index(method)-rep+1) % len(METHODS),
                   status=run["status"], matched=False)
        rows.append(row)
        if run["status"] != "COMPLETED" or run["cached"]:
            if run["cached"]:
                row["status"] = "CACHED"
            continue
        check(run["calls_hash"] and calls.setdefault((n, method), run["calls_hash"])
              == run["calls_hash"], "nonidentical calls")
        sec = seconds(run["elapsed"])
        cores = run["cores"]
        check(sec > 0 and type(cores) is int and cores > 0, "invalid allocation")
        matched = (run["environment"] == data["environment"] and
                   cores == data["cores"] <= 16 and run["verified_caps"] is True)
        residues = sum(length for _, length in queries[:n])
        row.update(elapsed_s=sec, queue_s=seconds(run["queue"]), matched=matched,
                   cpu_s=seconds(run["cpu"]), allocated_h=cores*sec/3600,
                   rss_bytes=memory(run["rss"]), rss_scope=run["rss_scope"],
                   disk_bytes=run["disk_bytes"], proteins_s=n/sec, residues_s=residues/sec,
                   residues=residues, calls_hash=run["calls_hash"])
        if matched:
            groups[n, method].append(row["allocated_h"])
            by_trial[key] = row["allocated_h"]
    for n in sizes:
        for method in METHODS:
            values = groups[n, method]
            summary.append(dict(n=n, method=method, matched_reps=len(values),
                                min_h=min(values, default=None), max_h=max(values, default=None),
                                median_h=median(values) if values else None))
        for rep in (1, 2, 3):
            for method in METHODS[3:]:
                extra = by_trial.get((n, method, rep))
                for ips in METHODS[:2]:
                    base = by_trial.get((n, ips, rep))
                    if not extra or not base:
                        continue
                    # External stage 06 recount of combined calls, not a sum of hits.
                    item = data.get("increments", {}).get(f"{n}/{ips}/{method}")
                    if item is None:
                        continue
                    check(item["hashes"] == [calls[n, ips], calls[n, method]],
                          "increment uses different calls")
                    count = len(unique(item["new_confirmed_ids"]))
                    additions.append(dict(n=n, rep=rep, ips=ips, transfer=method,
                                          combined_h=base+extra, added_h=extra,
                                          confirmed=count, confirmed_per_added_h=count/extra))
    return {"compute_replicates": rows, "cost_summary": summary, "increments": additions}


def brute_match(edges):
    """Exact cardinality oracle for tiny fixtures only."""
    left = list(edges)
    check(len(left) <= 8 and len(set().union(*edges.values())) <= 8, "fixture too large")

    def best(i, used):
        if i == len(left):
            return 0
        return max([best(i+1, used)] + [1 + best(i+1, used | {v})
                                       for v in set(edges[left[i]]) - used])
    return best(0, set())


def integrity(data):
    check(data["results"], "missing evidence")
    base, extended, keys = [], [], []
    for row in data["results"]:
        b = {name: row[name] for name in SCHEMA}
        keys.append(digest([b[k] for k in ("experiment", "tool", "setting", "query_set",
                                           "target_db", "stratum_axis", "stratum_bin", "metric")]))
        if row["available"] is True:
            truth, hits = unique(row["eligible_ids"]), unique(row["recovered_ids"])
            check(truth and hits <= truth, "bad recovery set")
            check(len(truth) == row["denominator"] and len(hits) == row["numerator"],
                  "count mismatch")
            check(math.isclose(len(hits)/len(truth), b["value"], abs_tol=1e-12),
                  "incorrect recovery fraction")
        else:
            check(row["available"] is False and all(row[k] is None for k in
                  ("value", "numerator", "denominator")), "unavailable must be null")
        extra = {k: v for k, v in row.items() if k not in ("eligible_ids", "recovered_ids")}
        extended.append(dict(extra, row_hash=digest(extra)))
    unique([(e["experiment"], e["row_hash"]) for e in extended])
    freq = Counter(keys)
    for key, e in zip(keys, extended):
        e["exported"] = freq[key] == 1 and e["available"]
        if e["exported"]:
            base.append({name: e[name] for name in SCHEMA})
    for case in data.get("matching_checks", []):
        check(brute_match(case["edges"]) == case["observed"], "matching mismatch")
    return {"results_long": base, "results_extended": extended}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["09", "10", "11"])
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    tables = {"09": clade, "10": cost, "11": integrity}[args.stage](payload)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if not rows:
            continue
        with (args.out / (name + ".tsv")).open("w", newline="") as stream:
            columns = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({name: len(rows) for name, rows in tables.items()}))


if __name__ == "__main__":
    main()
