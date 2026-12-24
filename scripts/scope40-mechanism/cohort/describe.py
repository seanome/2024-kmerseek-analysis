"""Audit archived SCOPe directed pairs. No ranking or structural inference."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def summarize(domains, pairs, omit=()):
    labels = {}
    for row in domains:
        key = row["domain_id"]
        parts = tuple(row["scop_id"].split("."))
        if key in labels or len(parts) != 4 or not all(parts):
            raise ValueError(f"Invalid domain {key}")
        labels[key] = parts
    sf = {key: ".".join(parts[:3]) for key, parts in labels.items()}
    families = Counter(labels.values())
    sizes = Counter(sf.values())
    folds = Counter(x[:2] for x in labels.values())
    eligible = {key for key, x in labels.items()
                if 1 < families[x] < sizes[sf[key]] < folds[x[:2]]}
    counts, hits = Counter(), Counter()
    seen = set()
    for row in pairs:
        q, t = row["query"], row["target"]
        a, b = labels[q], labels[t]
        level = ("family" if a == b else
                 "superfamily" if a[:3] == b[:3] else "fold")
        if (q == t or (q,t) in seen or a[:2] != b[:2] or row["label"] != level
                or row["q_sccs"] != ".".join(a) or row["t_sccs"] != ".".join(b)):
            raise ValueError(f"Inconsistent directed pair {q}, {t}")
        seen.add((q,t))
        counts[level] += 1
        if level != "fold":
            hits[sf[q]] += 1
    kept = {(q,t) for q,t in seen if sf[q] not in omit and sf[t] not in omit}
    possible = {s: n*(n-1) for s,n in sizes.items() if n > 1 and s not in omit}
    total = sum(possible.values())
    observed = sum(hits[s] for s in possible)
    baseline = observed / total if total else None
    table = []
    for s,n in possible.items():
        ratio = hits[s]/n/baseline if baseline else None
        log2 = math.log2(ratio) if ratio else ("-inf" if ratio == 0 else "NA")
        table.append((s,hits[s],n,ratio if ratio is not None else "NA",log2))
    table.sort(key=lambda r: (-r[3] if baseline else 0,-r[1],r[0]))
    return dict(domains=len(labels), directed=len(seen), tiers=dict(counts),
                unordered=len({tuple(sorted(pair)) for pair in seen}),
                jointly_eligible_queries=len(eligible),
                directed_from_eligible_queries=sum(q in eligible for q,t in seen),
                excluded_superfamilies=sorted(omit), retained_directed=len(kept),
                within_sf_hits=observed, within_sf_possible=total), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    groups = ["c.37.1","c.2.1","c.3.1"]
    runs = []
    for omit in [[], *[[s] for s in groups], groups]:
        summary, table = summarize(records(args.domains),records(args.pairs),omit)
        runs.append(summary)
        if not omit:
            top = table[:10]
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.domains,args.pairs)]
    (args.out/"summary.json").write_text(json.dumps(
        dict(domains_sha256=hashes[0], pairs_sha256=hashes[1], runs=runs),
        sort_keys=True, indent=2)+"\n")
    with (args.out/"top10.tsv").open("w",newline="") as stream:
        writer = csv.writer(stream,delimiter="\t",lineterminator="\n")
        writer.writerow(["superfamily","hits","possible","ratio","log2_ratio"])
        writer.writerows(top)


if __name__ == "__main__":
    main()
