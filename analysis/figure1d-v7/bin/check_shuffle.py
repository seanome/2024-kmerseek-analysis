#!/usr/bin/env python3
"""Check a dipeptide-preserving shuffle against its source FASTA, for the benchmark queries.

For each query: same length, same residue counts, same dipeptide counts, identity to the
source (fraction of positions with the same residue), whether the shuffle equals the source,
and whether two shuffles are identical. Writes one TSV row per query and a summary JSON.
"""
import argparse
import json
from collections import Counter

from subset_fasta import records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real", required=True)
    ap.add_argument("--shuffled", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    real = dict(records(a.real))
    shuf = dict(records(a.shuffled))
    queries = open(a.queries).read().split()
    rows, by_seq = [], Counter()
    for q in queries:
        r, s = real[q].upper(), shuf[q].upper()
        di = lambda x: Counter(x[i:i + 2] for i in range(len(x) - 1))  # noqa: E731
        ident = sum(x == y for x, y in zip(r, s)) / len(r)
        rows.append((q, len(r), len(s), Counter(r) == Counter(s), di(r) == di(s), r[0] == s[0],
                     ident, r == s, sum(c not in "ACDEFGHIKLMNPQRSTVWY" for c in r)))
        by_seq[s] += 1
    with open(a.out_tsv, "w") as fh:
        fh.write("query\tlen_real\tlen_shuffled\tsame_residues\tsame_dipeptides\tsame_first\t"
                 "identity\tidentical\tnonstandard_residues\n")
        for row in rows:
            fh.write("\t".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row) + "\n")
    ids = sorted(x[6] for x in rows)
    summary = {
        "n_queries": len(rows),
        "same_length": sum(x[1] == x[2] for x in rows),
        "same_residue_counts": sum(x[3] for x in rows),
        "same_dipeptide_counts": sum(x[4] for x in rows),
        "identical_to_source": sum(x[7] for x in rows),
        "duplicate_shuffles": sum(v - 1 for v in by_seq.values() if v > 1),
        "identity_mean": sum(ids) / len(ids),
        "identity_median": ids[len(ids) // 2],
        "identity_p99": ids[int(0.99 * (len(ids) - 1))],
        "identity_max": ids[-1],
        "queries_identity_ge_0.5": sum(i >= 0.5 for i in ids),
        "queries_with_nonstandard_residues": sum(x[8] > 0 for x in rows),
    }
    with open(a.out_json, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    # A dinucleotide-preserving shuffle keeps length, residue counts and dipeptide counts; stop the
    # job (make_shuffles.sbatch runs under set -e) if any query lost one of them.
    bad = {k: summary[k] for k in ("same_length", "same_residue_counts", "same_dipeptide_counts")
           if summary[k] != summary["n_queries"]}
    if bad:
        raise SystemExit(f"shuffle check failed for {a.out_json}: {bad} of {summary['n_queries']} queries")


if __name__ == "__main__":
    main()
