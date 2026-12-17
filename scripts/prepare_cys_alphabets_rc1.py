#!/usr/bin/env python3
"""Prepare Olga's ten inclusive alphabet ranges, with measured pilot extrapolations."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from prepare_cys_v060 import memory_gb, hours, RC1_SHA

RANGES = {
    "hp_kyte_doolittle2": (17, 39),
    "hp_lehninger2": (15, 30),
    "hp_lehninger_c_nonpolar2": (15, 31),
    "hp_lehninger_hpc3": (15, 29),
    "hp_pbotc_1st_ed2": (17, 30),
    "hp_pbotc_1st_ed_hpc3": (15, 31),
    "hp_thomas_dill2": (16, 36),
    "hp_thomas_dill_no_c2": (16, 39),
    "aro_hyd_arg_chg_pol5": (8, 17),
    "aro_hyd_chg_pol4": (8, 18),
}
CLADES = ("Arthropoda", "Cnidaria", "Mollusca")


def predict(history):
    traces = sorted((history / "pilot-alphabets").glob("*.trace.txt"))
    if not traces:
        raise ValueError("Missing alphabet pilot measurements")
    latest = {}
    provenance = []
    for trace in traces:
        provenance.append(
            dict(path=str(trace), sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
        )
        for row in csv.DictReader(trace.open(), delimiter="\t"):
            if row["process"] not in ("indexReference", "searchQueries"):
                continue
            _, alphabet, k = row["tag"].split()
            latest[(row["process"], alphabet, int(k[1:]))] = row
    if any(
        r["status"] not in ("COMPLETED", "CACHED") or r["exit"] != "0"
        for r in latest.values()
    ):
        raise ValueError("Unresolved alphabet pilot failure; inspect before launch")
    predictions = []
    for alphabet, (lo, hi) in RANGES.items():
        # New alphabets borrow the closest measured alphabet size. This is an
        # extrapolation, not a measured bound on their composition-dependent cost.
        proxy = (
            alphabet
            if any(a == alphabet for _, a, _ in latest)
            else (
                "hp_thomas_dill_no_c2"
                if alphabet.endswith("2")
                else "hp_pbotc_1st_ed_hpc3" if alphabet.endswith("3") else "gbmr4"
            )
        )
        available = sorted({k for _, a, k in latest if a == proxy})
        for k in range(lo, hi + 1):
            source_k = max((x for x in available if x <= k), default=min(available))
            seed_factor = int(proxy[-1]) ** max(0, source_k - k)
            measurements = [
                latest[(p, proxy, source_k)]
                for p in ("indexReference", "searchQueries")
            ]
            # Full references have 25x the pilot residues. Search memory grew up
            # to 50x in the earlier full runs. RC1 full cys indexes took up to
            # ~4x longer than the earlier build; reserve that factor for fitting.
            mem = math.ceil(
                max(
                    memory_gb(measurements[0]["peak_rss"]) * 25,
                    memory_gb(measurements[1]["peak_rss"]) * 50,
                )
                * 1.3
                * seed_factor
            )
            runtime = (
                hours(measurements[0]["realtime"]) * 25 * 4
                + hours(measurements[1]["realtime"]) * 500
            ) * seed_factor
            mem = max(32, mem)
            if 180 < mem < 256:
                mem = 256
            if mem > 500 or runtime > 20:
                raise ValueError(
                    "Prediction exceeds launch limit: %s k%s" % (alphabet, k)
                )
            predictions.append(
                dict(
                    alphabet=alphabet,
                    ksize=k,
                    memory_gb=mem,
                    hours=max(0.25, runtime),
                    proxy=proxy,
                    proxy_k=source_k,
                    successful_jobs=[r["native_id"] for r in measurements],
                    basis=(
                        "pilot extrapolation; alphabet composition unmeasured"
                        if proxy != alphabet
                        else "same alphabet pilot extrapolation"
                    ),
                )
            )
    return predictions, provenance


def prepare(history, out):
    predictions, provenance = predict(history)
    rows, resources = [], {}
    for alphabet in RANGES:
        batch, elapsed, members = 0, 0, []
        groups = []
        for r in [r for r in predictions if r["alphabet"] == alphabet]:
            if members and (elapsed + r["hours"] > 20 or len(members) == 4):
                groups.append(members)
                members, elapsed = [], 0
            members.append(r)
            elapsed += r["hours"]
        if members:
            groups.append(members)
        for batch, members in enumerate(groups):
            mem = max(r["memory_gb"] for r in members)
            queue = "bigmem" if mem > 180 else "hns"
            request = dict(
                memory_gb=mem,
                hours=max(1, math.ceil(sum(r["hours"] for r in members))),
                cpus=max(8, math.ceil(mem / (64 if queue == "bigmem" else 26))),
                queue=queue,
            )
            for clade in CLADES:
                resources["phylum=%s %s batch%s" % (clade, alphabet, batch)] = request
            for r in members:
                rows.append(
                    dict(
                        alphabet=alphabet,
                        ksize=r["ksize"],
                        scaled=1,
                        extend="false",
                        mask="false",
                        moltype=alphabet,
                        batch=batch,
                    )
                )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "settings.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    (out / "predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    config = """params.alphabet_batches = true
params.restart_resources = new groovy.json.JsonSlurper().parse(new File(launchDir.toString(), 'resources.json'))
params.kmerseek_sha = '%s'
params.pr_same_from = 'region-length-scaled'
process.clusterOptions = ''
executor.queueSize = 200
process { withName: 'alphabetBatch' {
    maxForks = 200
    maxRetries = 0
    errorStrategy = 'terminate'
""" % RC1_SHA
    for directive, field, suffix in [
        ("memory", "memory_gb", ".GB"),
        ("time", "hours", ".h"),
        ("cpus", "cpus", ""),
        ("queue", "queue", ""),
    ]:
        config += (
            '    %s = { params.restart_resources["phylum=${excluded} ${alphabet} batch${batch}"].%s%s }\n'
            % (directive, field, suffix)
        )
    config += "} }\n"
    (out / "restart.config").write_text(config)
    print(
        "%s settings, %s searches, %s batched jobs"
        % (len(rows), len(rows) * 3, len(resources))
    )
    print(
        "Memory: %s-%s GB; time: %s-%s h"
        % (
            min(r["memory_gb"] for r in resources.values()),
            max(r["memory_gb"] for r in resources.values()),
            min(r["hours"] for r in resources.values()),
            max(r["hours"] for r in resources.values()),
        )
    )
    return rows, resources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.history, args.out)
