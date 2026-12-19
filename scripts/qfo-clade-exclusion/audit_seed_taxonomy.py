"""Audit whether Pfam seed names alone can identify training organisms."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from prepare import checksum


def audit(seed, speclist):
    pattern = re.compile(r"^([A-Z0-9]+)\s+[A-Z]\s+(\d+):")
    codes = set()
    with open(speclist) as handle:
        for line in handle:
            match = pattern.match(line)
            if match:
                codes.add(match[1])
    counts = Counter()
    fields = Counter()
    missing = Counter()
    with gzip.open(seed, "rt") as handle:
        for line in handle:
            if line.startswith("#=GF AC"):
                counts["families"] += 1
            if not line.startswith("#=GS"):
                continue
            parts = line.split()
            fields[parts[2]] += 1
            if parts[2] != "AC":
                continue
            counts["seed_regions"] += 1
            code = parts[1].split("/")[0].rsplit("_", 1)[-1]
            if code not in codes:
                counts["unmapped_mnemonic_regions"] += 1
                missing[code] += 1
            elif code.startswith("9"):
                counts["group_mnemonic_regions"] += 1
    return {
        "counts": dict(counts),
        "sequence_annotation_fields": dict(fields),
        "most_frequent_unmapped_codes": missing.most_common(12),
        "source_sha256": {"seed": checksum(seed), "speclist": checksum(speclist)},
        "status": "exact_accession_taxonomy_required_before_exclusion",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--speclist", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.seed, args.speclist)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["counts"], indent=2))
