"""Apply the shared exclusion ranks to the existing Swiss-Prot ablation registry."""

import argparse
import copy
import csv
import json
from pathlib import Path

from prepare import RANKS, checksum


def make_plan(source, rows):
    requested = {
        k for k, v in source.items() if isinstance(v, dict) and v.get("annotate_query")
    }
    if {(r["label"], r["excluded_rank"]) for r in rows} != {
        (s, r) for s in requested for r in RANKS
    }:
        raise ValueError(
            "Manifest must cover every existing Swiss-Prot query at all requested ranks"
        )
    if len(rows) != len(requested) * len(RANKS):
        raise ValueError("Duplicate manifest rows")
    result = {}
    for rank in RANKS:
        registry = copy.deepcopy(source)
        available, missing = [], []
        for row in rows:
            if row["excluded_rank"] != rank:
                continue
            label = row["label"]
            valid = row["status"] == "planned"
            if valid and not (row["excluded_name"] and row["excluded_taxid"]):
                raise ValueError("A planned exclusion requires a taxon ID and name")
            registry[label]["annotate_query"] = valid
            registry[label]["annotate_clade"] = row["excluded_name"] if valid else None
            registry[label]["annotate_exclusion_rank"] = rank
            registry[label]["annotate_excluded_taxid"] = row["excluded_taxid"] or None
            (available if valid else missing).append(label)
        result[rank] = {
            "registry": registry,
            "species": sorted(available),
            "unavailable": sorted(missing),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()
    with args.manifest.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    plan = make_plan(json.loads(args.registry.read_text()), rows)
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ranks": list(RANKS),
        "registry_sha256": checksum(args.registry),
        "manifest_sha256": checksum(args.manifest),
        "runs": [],
    }
    for rank, values in plan.items():
        registry = f"registry.{rank}.json"
        (args.outdir / registry).write_text(
            json.dumps(values.pop("registry"), indent=2) + "\n"
        )
        config = f"ablation.{rank}.config"
        # Relative paths resolve against the launch directory; copy these input files there.
        body = (
            "params {\n"
            + f"    registry = '{registry}'\n"
            + f"    species = '{','.join(values['species'])}'\n"
            + f"    outdir = 'results/{rank}'\n"
            + "    exclude_clade = null\n    query_fasta = null\n}\n"
        )
        (args.outdir / config).write_text(body)
        summary["runs"].append(dict(rank=rank, config=config, **values))
    (args.outdir / "plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
