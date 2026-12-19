"""Resolve Pfam seed taxa, rebuild excluded-clade models, and collect pilot scores."""

import argparse
import csv
import gzip
import io
import hashlib
import re
import json
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request


def families(path, limit=0):
    block = []
    emitted = 0
    with gzip.open(path, "rt") as handle:
        for line in handle:
            block.append(line)
            if line.strip() == "//":
                yield parse_family(block)
                block = []
                emitted += 1
                if limit and emitted >= limit:
                    return
    if block:
        raise ValueError("Incomplete Stockholm record")


def parse_family(lines):
    accession, sequences, accessions = None, {}, {}
    for line in lines:
        fields = line.split()
        if line.startswith("#=GF AC"):
            accession = fields[2]
        elif line.startswith("#=GS") and fields[2] == "AC":
            accessions[fields[1]] = fields[3]
        elif fields and not line.startswith("#") and fields[0] != "//":
            name, fragment = fields
            sequences[name] = sequences.get(name, "") + fragment
    if not accession or not sequences or set(sequences) != set(accessions):
        raise ValueError(
            "Family lacks an accession, aligned sequence, or exact sequence accession"
        )
    if len({len(s) for s in sequences.values()}) != 1:
        raise ValueError(f"Unequal alignment lengths in {accession}")
    return accession, sequences, accessions


def request(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return response.read().decode(), response.headers.get(
                    "X-UniProt-Release", ""
                )
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def resolve(args):
    needed = sorted(
        {a for _, _, ids in families(args.seed, args.limit) for a in ids.values()}
    )
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "taxonomy.json"
    saved = (
        json.loads(cache.read_text())
        if cache.exists()
        else {"taxa": {}, "releases": []}
    )
    taxa = saved["taxa"]
    missing = [a for a in needed if a not in taxa]
    for start in range(0, len(missing), 100):
        batch = missing[start : start + 100]
        query = urllib.parse.urlencode(
            {
                "accessions": ",".join(sorted({key.split(".")[0] for key in batch})),
                "fields": "accession,organism_id",
                "format": "tsv",
            }
        )
        body, release = request(
            "https://rest.uniprot.org/uniprotkb/accessions?" + query
        )
        if not release:
            raise ValueError("UniProt response has no release identifier")
        if saved["releases"] and release not in saved["releases"]:
            raise ValueError("UniProt release changed during taxonomy retrieval")
        saved["releases"] = [release]
        for row in csv.DictReader(io.StringIO(body), delimiter="\t"):
            acc = row["Entry"]
            keys = [key for key in batch if key.split(".")[0] == acc]
            if keys:
                taxid = int(row["Organism (ID)"])
                if taxid <= 0:
                    raise ValueError(f"Invalid taxon for {acc}")
                for key in keys:
                    taxa[key] = taxid
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(saved, sort_keys=True) + "\n")
        temp.replace(cache)
        print(
            f"taxonomy {min(start+100,len(missing))}/{len(missing)} requested",
            flush=True,
        )
        time.sleep(0.1)
    saved.setdefault("archive", {})
    saved.setdefault("archive_errors", {})
    for key in [a for a in needed if a not in taxa]:
        try:
            accession, sequence_version = key.rsplit(".", 1)
            body, _ = request(
                f"https://rest.uniprot.org/unisave/{accession}?format=json"
            )
            versions = [
                v
                for v in json.loads(body)["results"]
                if int(v["sequenceVersion"]) == int(sequence_version)
            ]
            if not versions:
                raise ValueError("Seed sequence version not found in UniSave")
            version = max(versions, key=lambda v: int(v["entryVersion"]))
            url = f'https://rest.uniprot.org/unisave/{accession}?format=txt&versions={version["entryVersion"]}'
            record, _ = request(url)
            matches = set(re.findall(r"^OX   NCBI_TaxID=(\d+)", record, re.M))
            if len(matches) != 1:
                raise ValueError("Archive does not identify one taxon")
            taxa[key] = int(matches.pop())
            saved["archive"][key] = {
                "entry_version": version["entryVersion"],
                "sequence_version": int(sequence_version),
                "taxid": taxa[key],
                "url": url,
                "sha256": hashlib.sha256(record.encode()).hexdigest(),
            }
            saved["archive_errors"].pop(key, None)
        except Exception as exc:
            saved["archive_errors"][key] = str(exc)
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps(saved, sort_keys=True) + "\n")
        temp.replace(cache)
        print(
            f'archive taxonomy {key}: {"resolved" if key in taxa else "unresolved"}',
            flush=True,
        )
    unresolved = [a for a in needed if a not in taxa]
    (out / "unresolved.txt").write_text("".join(a + "\n" for a in unresolved))
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} seed accessions unresolved; refusing to train"
        )
    (out / "taxonomy.tsv").write_text(
        "accession\ttaxid\n" + "".join(f"{a}\t{taxa[a]}\n" for a in needed)
    )
    (out / "resolved.json").write_text(
        json.dumps(
            {
                "seed_accessions": len(needed),
                "family_limit": args.limit,
                "uniprot_releases": saved["releases"],
            }
        )
        + "\n"
    )


def read_taxonomy(nodes_path, merged_path):
    nodes, merged = {}, {}
    for path, result in [(nodes_path, nodes), (merged_path, merged)]:
        with open(path) as handle:
            for line in handle:
                fields = [f.strip() for f in line.split("|")]
                result[int(fields[0])] = int(fields[1])
    return nodes, merged


def descendant(taxid, excluded, nodes, merged):
    seen = set()
    while taxid != 1:
        if taxid in seen:
            raise ValueError(f"Taxonomy cycle at {taxid}")
        seen.add(taxid)
        if taxid in merged:
            taxid = merged[taxid]
            continue
        if taxid not in nodes:
            raise ValueError(f"Unresolved taxonomy ID {taxid}")
        if taxid == excluded:
            return True
        taxid = nodes[taxid]
    return False


def filter_family(family, taxa, excluded, nodes, merged):
    accession, sequences, accessions = family
    keep = {}
    for name, sequence in sequences.items():
        taxid = taxa[accessions[name]]
        is_excluded = descendant(taxid, excluded, nodes, merged)
        if (
            excluded
            and not is_excluded
            and (taxid == 1 or descendant(excluded, taxid, nodes, merged))
        ):
            raise ValueError(
                f"Training taxon {taxid} is broader than excluded taxon {excluded}"
            )
        if not is_excluded:
            keep[name] = sequence
    return accession, keep, len(sequences) - len(keep)


def train(args):
    nodes, merged = read_taxonomy(args.nodes, args.merged)
    with open(args.taxonomy) as handle:
        taxa = {
            r["accession"]: int(r["taxid"])
            for r in csv.DictReader(handle, delimiter="\t")
        }
    rows = []
    with open("retained.sto", "w") as out:
        for family in families(args.seed, args.limit):
            accession, keep, removed = filter_family(
                family, taxa, args.exclude, nodes, merged
            )
            rows.append(
                {
                    "family": accession,
                    "kept": len(keep),
                    "removed": removed,
                    "status": "trainable" if keep else "no_training_sequences",
                }
            )
            if keep:
                out.write(
                    f"# STOCKHOLM 1.0\n#=GF ID {accession}\n#=GF AC {accession}\n"
                )
                for name, seq in keep.items():
                    out.write(f"{name} {seq}\n")
                out.write("//\n")
    with open("families.tsv", "w") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["family", "kept", "removed", "status"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    trainable = sum(bool(r["kept"]) for r in rows)
    if trainable:
        with open("hmmbuild.log", "w") as log:
            subprocess.run(
                [
                    "hmmbuild",
                    "--amino",
                    "--cpu",
                    str(args.cpus),
                    "models.hmm",
                    "retained.sto",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        subprocess.run(["hmmpress", "models.hmm"], check=True)
    else:
        Path("models.hmm").touch()
    Path("training.json").write_text(
        json.dumps(
            {
                "excluded_taxid": args.exclude,
                "families_total": len(rows),
                "families_trained": trainable,
                "sequences_removed": sum(r["removed"] for r in rows),
                "threshold_policy": "raw scores only; curated GA thresholds deliberately omitted",
            }
        )
        + "\n"
    )


def search(args):
    training = json.loads((Path(args.models) / "training.json").read_text())
    count = 0
    with open(args.query) as src, open("queries.fasta", "w") as out:
        for line in src:
            if line.startswith(">"):
                if args.query_limit and count >= args.query_limit:
                    break
                count += 1
            out.write(line)
    if not count:
        raise ValueError("Query FASTA is empty")
    if training["families_trained"]:
        with open("hmmscan.log", "w") as log:
            subprocess.run(
                [
                    "hmmscan",
                    "--cpu",
                    str(args.cpus),
                    "--noali",
                    "-E",
                    "1000",
                    "--domE",
                    "1000",
                    "-Z",
                    str(training["families_total"]),
                    "--domZ",
                    str(training["families_total"]),
                    "--domtblout",
                    "domains.tsv",
                    str(Path(args.models) / "models.hmm"),
                    "queries.fasta",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    else:
        Path("domains.tsv").write_text(
            "# No models retained; not an annotation-negative result.\n"
        )
    Path("search.json").write_text(
        json.dumps(
            {
                "query_proteins": count,
                "families_searched": training["families_trained"],
                "search_space_models": training["families_total"],
                "status": "raw_scores" if training["families_trained"] else "no_models",
                "reporting_evalue": 1000,
                "calibrated_annotations": False,
            }
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("resolve")
    r.add_argument("--seed", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--outdir", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", required=True)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--taxonomy", required=True)
    t.add_argument("--nodes", required=True)
    t.add_argument("--merged", required=True)
    t.add_argument("--exclude", type=int, required=True)
    t.add_argument("--cpus", type=int, default=1)
    s = sub.add_parser("search")
    s.add_argument("--query", required=True)
    s.add_argument("--models", required=True)
    s.add_argument("--query-limit", type=int, default=0)
    s.add_argument("--cpus", type=int, default=1)
    args = p.parse_args()
    {"resolve": resolve, "train": train, "search": search}[args.command](args)


if __name__ == "__main__":
    main()
