"""Validate Swiss-Prot inputs and measure earlier sequence-search traces before launch."""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from pfam_worker import read_taxonomy, descendant


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seconds(value):
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}
    return sum(
        float(n) * units[u] for n, u in re.findall(r"([\d.]+)(ms|s|m|h|d)", value)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--qfo", type=Path, required=True)
    p.add_argument("--taxonomy", type=Path, required=True)
    p.add_argument("--trace-root", type=Path, action="append", required=True)
    args = p.parse_args()
    data = args.root / "inputs"
    hashes = {
        "uniprot_sprot.dat.gz": "9dbe6dee59163d4c47ff450e6923b71c5063f0f8d45503012846e1c439a71fd3",
        "UP000005408_29159.fasta.gz": "9dab4d1e11d5cd2193f82ca071a3ff00fce72730b910dc6dd110dc3289252830",
    }
    for name, expected in hashes.items():
        if checksum(data / name) != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    oyster = data / "UP000005408_29159.fasta"
    with gzip.open(data / "UP000005408_29159.fasta.gz", "rb") as src, oyster.open(
        "wb"
    ) as dst:
        shutil.copyfileobj(src, dst)
    audit = {"input_sha256": hashes, "queries": {}, "clade_counts": {}, "history": {}}
    registries = {}
    clade_taxids = {}
    for rank in ("order", "class", "subphylum"):
        registry = json.loads(
            (args.code / f"design/swissprot/registry.{rank}.json").read_text()
        )
        for name, row in registry.items():
            if not isinstance(row, dict) or not row.get("annotate_query"):
                continue
            if name == "cgigas":
                path = oyster
            else:
                relative = (
                    row.get("staged_fasta")
                    or f"{row['qfo_subdir']}/{row['qfo_proteome']}_{row['taxon_id']}.fasta"
                )
                path = args.qfo / relative
            if name not in audit["queries"]:
                with path.open() as handle:
                    count = sum(line.startswith(">") for line in handle)
                if count == 0:
                    raise ValueError(f"Empty query: {path}")
                audit["queries"][name] = {
                    "path": str(path),
                    "proteins": count,
                    "sha256": checksum(path),
                }
            # Registry paths are relative to qfo_dir. The launch uses root as qfo_dir.
            row["staged_fasta"] = (
                str(path.relative_to(args.root))
                if path.is_relative_to(args.root)
                else str(Path("qfo") / path.relative_to(args.qfo))
            )
            row["annotate_clade_rank"] = rank
            audit["clade_counts"][row["annotate_clade"]] = 0
            clade_taxids[row["annotate_clade"]] = int(row["annotate_excluded_taxid"])
        registries[rank] = registry
    link = args.root / "qfo"
    if not link.exists():
        link.symlink_to(args.qfo, target_is_directory=True)
    nodes, merged = read_taxonomy(
        args.taxonomy / "nodes.dmp", args.taxonomy / "merged.dmp"
    )
    source_counts = collections.Counter()
    taxids = set()
    with gzip.open(data / "uniprot_sprot.dat.gz", "rt") as handle:
        for line in handle:
            if line.startswith("OX "):
                taxids.update(map(int, re.findall(r"NCBI_TaxID=(\d+)", line)))
            elif line.startswith("//"):
                if len(taxids) != 1:
                    raise ValueError(
                        f"Record must identify exactly one taxon: {taxids}"
                    )
                source_counts[taxids.pop()] += 1
    excluded = {}
    for clade, clade_id in clade_taxids.items():
        members = []
        for taxid, count in source_counts.items():
            inside = descendant(taxid, clade_id, nodes, merged)
            if not inside and (
                taxid == 1 or descendant(clade_id, taxid, nodes, merged)
            ):
                raise ValueError(f"Ambiguous source taxon {taxid} for {clade}")
            if inside:
                members.append(taxid)
                audit["clade_counts"][clade] += count
        excluded[clade] = {"excluded_taxid": clade_id, "source_taxids": sorted(members)}
    audit["swissprot_records"] = sum(source_counts.values())
    audit["taxonomy_sha256"] = {
        name: checksum(args.taxonomy / name) for name in ("nodes.dmp", "merged.dmp")
    }
    absent = [k for k, v in audit["clade_counts"].items() if not v]
    if absent:
        raise ValueError(f"Clades absent from Swiss-Prot taxonomy: {absent}")
    (args.root / "taxon_exclusions.json").write_text(
        json.dumps(excluded, indent=2) + "\n"
    )
    histories = collections.defaultdict(list)
    for root in args.trace_root:
        for path in sorted(
            set(root.glob("trace*.txt"))
            | set(root.glob("*/trace*.txt"))
            | set(root.glob("runs/*/trace*.txt"))
        ):
            with path.open() as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    match = re.search(
                        r":(phmmerSearch|jackhmmerSearch|mmseqs2Search|buildReference|splitQuery|computeDarkSet) \(",
                        row.get("name", ""),
                    )
                    if match:
                        histories[match[1]].append(dict(row, trace=str(path)))
    floors = {
        "phmmerSearch": 4,
        "jackhmmerSearch": 24,
        "mmseqs2Search": 4,
        "buildReference": 4,
        "splitQuery": 2,
        "computeDarkSet": 4,
    }
    config = [
        "process {",
        "  queue = 'normal,hns'",
        "  clusterOptions = ''",
        "  maxForks = 50",
    ]
    for process, floor in floors.items():
        rows = histories[process]
        elapsed = max((seconds(r.get("realtime", "")) for r in rows), default=0)
        hours = max(floor, math.ceil(elapsed * 1.5 / 3600))
        if hours > 168:
            raise ValueError(f"{process} needs more than seven days")
        search = process.endswith("Search")
        memory, cpus = (64, 16) if search else (32, 4)
        config.append(
            f"  withName: {process} {{ cpus = {cpus}; memory = '{memory} GB'; time = '{hours}h' }}"
        )
        audit["history"][process] = {
            "observations": len(rows),
            "longest_seconds": elapsed,
            "first_cpus": cpus,
            "first_memory_gb": memory,
            "first_hours": hours,
            "failures": [r for r in rows if r["status"] in ("FAILED", "ABORTED")],
        }
    config += ["}", "executor { queueSize = 50; submitRateLimit = '5/1min' }"]
    (args.root / "resources.config").write_text("\n".join(config) + "\n")
    for rank, registry in registries.items():
        launch = args.root / rank
        launch.mkdir(exist_ok=True)
        (launch / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
        species = sorted(
            (
                k
                for k, v in registry.items()
                if isinstance(v, dict) and v.get("annotate_query")
            ),
            key=lambda k: audit["queries"][k]["proteins"],
        )
        (launch / "species.txt").write_text(",".join(species) + "\n")
    (args.root / "preflight.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
