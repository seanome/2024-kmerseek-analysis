"""Count nested Swiss-Prot exclusions for mouse, fruit fly and E. coli."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from prepare import checksum

GROUPS = {
    "mouse": ["Mus musculus", "Mus", "Muridae", "Rodentia", "Mammalia"],
    "fly": [
        "Drosophila melanogaster",
        "Drosophila",
        "Drosophilidae",
        "Diptera",
        "Insecta",
    ],
    "ecoli": [
        "Escherichia coli",
        "Escherichia",
        "Enterobacteriaceae",
        "Enterobacterales",
        "Gammaproteobacteria",
    ],
}
RANKS = ["species", "genus", "family", "order", "class"]


def count(path):
    cumulative = {k: [0] * 5 for k in GROUPS}
    added = {k: [Counter() for _ in range(5)] for k in GROUPS}
    total = 0
    excluded_host_named = {k: Counter() for k in GROUPS}
    os_lines, oc_lines = [], []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            tag = line[:2]
            if tag == "OS":
                os_lines.append(line[5:].strip())
            elif tag == "OC":
                oc_lines.append(line[5:].strip())
            elif tag == "//":
                total += 1
                organism = " ".join(os_lines).rstrip(".")
                taxa = {x.strip().rstrip(".") for x in " ".join(oc_lines).split(";")}
                # Match the original species rule, including strains and subspecies.
                for key, groups in GROUPS.items():
                    species_prefix = organism.startswith(groups[0])
                    if species_prefix and groups[1] not in taxa:
                        excluded_host_named[key][organism] += 1
                    flags = [species_prefix and groups[1] in taxa]
                    flags.extend(group in taxa for group in groups[1:])
                    if any(flags):
                        if flags != sorted(flags):
                            raise ValueError(f"Non-nested lineage: {organism}: {flags}")
                        added[key][flags.index(True)][organism] += 1
                        for i, flag in enumerate(flags):
                            cumulative[key][i] += flag
                os_lines, oc_lines = [], []
    return {
        "source_filename": Path(path).name,
        "source_sha256": checksum(path),
        "entries": total,
        "excluded_host_named_records": {
            k: dict(v) for k, v in excluded_host_named.items()
        },
        "ranks": RANKS,
        "groups": GROUPS,
        "cumulative_proteins_removed": cumulative,
        "additional_organism_records": {
            key: [dict(c.most_common()) for c in counters]
            for key, counters in added.items()
        },
        "organism_count_warning": "Organism labels may distinguish strains; these are not species counts.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--swissprot", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = count(args.swissprot)
    if args.output.suffix == ".gz":
        with gzip.open(args.output, "wt") as handle:
            json.dump(data, handle, indent=2)
    else:
        args.output.write_text(json.dumps(data, indent=2) + "\n")
    print("Entries:", data["entries"])
    print(json.dumps(data["cumulative_proteins_removed"], indent=2))
    print("Mouse genus adds:", data["additional_organism_records"]["mouse"][1])
