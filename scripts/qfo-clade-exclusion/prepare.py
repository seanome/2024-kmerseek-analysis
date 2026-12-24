"""Prepare the order, class and subphylum exclusions selected from the Swiss-Prot plan."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

RANKS = ("order", "class", "subphylum")
FIELDS = (
    "label",
    "query_taxid",
    "proteome",
    "query_fasta",
    "excluded_rank",
    "excluded_taxid",
    "excluded_name",
    "model_key",
    "status",
)


def lineage(taxid, nodes, merged=None):
    merged = merged or {}
    seen = set()
    result = {}
    while taxid != 1:
        if taxid in seen:
            raise ValueError(f"Taxonomy cycle at {taxid}")
        seen.add(taxid)
        if taxid in merged:
            taxid = merged[taxid]
            continue
        if taxid not in nodes:
            raise ValueError(f"Taxonomy lacks taxid {taxid}")
        parent, rank = nodes[taxid]
        if rank in RANKS:
            if rank in result:
                raise ValueError(f"Repeated rank {rank} in lineage")
            result[rank] = taxid
        taxid = parent
    return result


def make_rows(registry, nodes, names, expected=78, merged=None, qfo_only=True):
    # Botryllus was added to the shared registry separately from QFO.
    queries = [r for r in registry if not qfo_only or r["proteome"].startswith("UP")]
    if len(queries) != expected:
        raise ValueError(f"Expected {expected} QFO proteomes; found {len(queries)}")
    for field in ("label", "proteome"):
        if len({r[field] for r in queries}) != expected:
            raise ValueError(f"Duplicate QFO {field}")
    rows = []
    for query in queries:
        taxid = int(query["taxon"])
        ranks = lineage(taxid, nodes, merged)
        for rank in RANKS:
            excluded = ranks.get(rank)
            if excluded is not None and excluded not in names:
                raise ValueError(f"No scientific name for {excluded}")
            rows.append(
                dict(
                    zip(
                        FIELDS,
                        (
                            query["label"],
                            taxid,
                            query["proteome"],
                            query.get("staged_fasta")
                            or f"{query['subdir']}/{query['proteome']}_{taxid}.fasta",
                            rank,
                            excluded or "",
                            names.get(excluded, ""),
                            f"taxid_{excluded}" if excluded else "",
                            "planned" if excluded else "unavailable_rank",
                        ),
                    )
                )
            )
    return rows


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--swissprot-registry", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    merged = {}
    with args.merged.open() as handle:
        for line in handle:
            fields = [f.strip() for f in line.split("|")]
            merged[int(fields[0])] = int(fields[1])
    nodes = {}
    with args.nodes.open() as handle:
        for line in handle:
            fields = [f.strip() for f in line.split("|")]
            nodes[int(fields[0])] = (int(fields[1]), fields[2])
    with args.registry.open() as handle:
        registry = list(csv.DictReader(handle, delimiter="\t"))
    swiss = []
    if args.swissprot_registry:
        source = json.loads(args.swissprot_registry.read_text())
        swiss = [
            dict(
                label=label,
                taxon=r["taxon_id"],
                proteome=r.get("qfo_proteome", label),
                subdir=r.get("qfo_subdir", ""),
                staged_fasta=r.get("staged_fasta", ""),
            )
            for label, r in source.items()
            if isinstance(r, dict) and r.get("annotate_query")
        ]
    wanted = set()
    for row in registry + swiss:
        if row in swiss or row["proteome"].startswith("UP"):
            wanted.update(lineage(int(row["taxon"]), nodes, merged).values())
    names = {}
    with args.names.open() as handle:
        for line in handle:
            fields = [f.strip() for f in line.split("|")]
            taxid = int(fields[0])
            if taxid in wanted and fields[3] == "scientific name":
                names[taxid] = fields[1]
    rows = make_rows(registry, nodes, names, merged=merged)
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "exclusions.tsv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    if swiss:
        swiss_rows = make_rows(
            swiss, nodes, names, expected=len(swiss), merged=merged, qfo_only=False
        )
        with (args.outdir / "swissprot_exclusions.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(swiss_rows)
    summary = {
        "ranks": RANKS,
        "qfo_proteomes": len(rows) // len(RANKS),
        "requested_comparisons": len(rows),
        "comparisons_with_rank": sum(r["status"] == "planned" for r in rows),
        "distinct_excluded_taxa": len(
            {r["excluded_taxid"] for r in rows if r["excluded_taxid"]}
        ),
        "unavailable_ranks": [r for r in rows if r["status"] != "planned"],
        "status": "comparison_manifest_not_execution_status",
        "source_sha256": {
            key: checksum(getattr(args, key))
            for key in ("registry", "nodes", "names", "merged")
        },
    }
    if swiss:
        summary["swissprot_queries"] = len(swiss)
        summary["swissprot_comparisons"] = len(swiss_rows)
        summary["swissprot_comparisons_with_rank"] = sum(
            r["status"] == "planned" for r in swiss_rows
        )
        summary["source_sha256"]["swissprot_registry"] = checksum(
            args.swissprot_registry
        )
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("source_sha256", "unavailable_ranks")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
