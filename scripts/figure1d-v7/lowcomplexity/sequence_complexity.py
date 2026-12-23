"""Low-complexity labels for every SCOPe40 domain and its seed-1 dipeptide shuffle.

Written before any Figure 1d score is read. Inputs come from existing tools: segmasker
(BLAST+) gives the masked intervals, seqkit fx2tab gives id and sequence. This script
only joins them and counts, per sequence and per alphabet of the Figure 1d settings:

- SEG: masked residues, masked share, the intervals (0-based, end exclusive);
- for the shuffled copy: the share of positions that kept the original residue;
- per alphabet, on the class sequence kmerseek 0.6.0 counts on (kmerseek_pr_same):
  Shannon entropy in bits, the most common class and its share, and the longest run of
  one class symbol.

Usage:
  sequence_complexity.py --real real.tsv --real-seg real.seg.txt \
      --shuffled shuffled.tsv --shuffled-seg shuffled.seg.txt \
      --manifest settings_manifest.json --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import polars as pl

from kmerseek_pr_same import alphabet_of_setting, class_sequence


def read_fx2tab(path: Path) -> dict[str, str]:
    """seqkit fx2tab -i output (id, sequence) as a dict, refusing duplicate ids."""
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            name, seq = line.rstrip("\n").split("\t")[:2]
            if name in out:
                raise ValueError(f"duplicate id {name} in {path}")
            out[name] = seq
    return out


def read_segmasker_intervals(path: Path) -> dict[str, list[tuple[int, int]]]:
    """segmasker -outfmt interval: a '>' header, then 'start - end' lines, 0-based and
    inclusive. Returned 0-based with the end exclusive. The id is the header's first word."""
    out: dict[str, list[tuple[int, int]]] = {}
    name = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in out:
                    raise ValueError(f"duplicate id {name} in {path}")
                out[name] = []
            else:
                start, end = (int(x) for x in line.split("-"))
                out[name].append((start, end + 1))
    return out


def class_stats(encoded: str) -> dict:
    counts = Counter(encoded)
    n = len(encoded)
    entropy = -sum(c / n * math.log2(c / n) for c in counts.values()) if n else float("nan")
    dominant, dominant_n = max(sorted(counts.items()), key=lambda kv: kv[1]) if n else ("", 0)
    best, best_symbol, current = 0, "", 0
    for i, ch in enumerate(encoded):
        current = current + 1 if i and ch == encoded[i - 1] else 1
        if current > best:
            best, best_symbol = current, ch
    return {
        "class_length": n,
        "n_classes": len(counts),
        "entropy_bits": entropy,
        "dominant_class": dominant,
        "dominant_class_fraction": dominant_n / n if n else float("nan"),
        "longest_run": best,
        "longest_run_class": best_symbol,
    }


def sequence_rows(name: str, seq: str, intervals, kind: str, original: str | None) -> dict:
    # segmasker's intervals can overlap: count each residue once
    masked = len(set().union(*(range(s, e) for s, e in intervals)))
    row = {
        "set": kind,
        "domain_id": name,
        "length": len(seq),
        "seg_masked_residues": masked,
        "seg_masked_fraction": masked / len(seq) if seq else float("nan"),
        "seg_n_intervals": len(intervals),
        "seg_intervals": ";".join(f"{s}-{e}" for s, e in intervals),
        "same_residue_as_source": None,
        "identical_to_source": None,
    }
    if original is not None:
        a, b = seq.upper(), original.upper()
        if len(a) != len(b):
            raise ValueError(f"{name}: shuffled length {len(a)} != source {len(b)}")
        row["same_residue_as_source"] = sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")
        row["identical_to_source"] = a == b
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--real-seg", type=Path, required=True)
    ap.add_argument("--shuffled", type=Path, required=True)
    ap.add_argument("--shuffled-seg", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    settings = manifest["primary_settings"] + manifest["robustness_settings"]
    alphabets = sorted({alphabet_of_setting(s) for s in settings})

    real = read_fx2tab(args.real)
    shuffled = read_fx2tab(args.shuffled)
    real_seg = read_segmasker_intervals(args.real_seg)
    shuffled_seg = read_segmasker_intervals(args.shuffled_seg)
    for label, seqs, seg in [("real", real, real_seg), ("shuffled", shuffled, shuffled_seg)]:
        if set(seqs) != set(seg):
            raise ValueError(f"{label}: {len(set(seqs) ^ set(seg))} ids differ between FASTA and segmasker")
    if set(real) != set(shuffled):
        raise ValueError("real and shuffled sets hold different ids")

    seq_rows, class_rows = [], []
    for kind, seqs, seg in [("real", real, real_seg), ("shuffled", shuffled, shuffled_seg)]:
        for name, seq in seqs.items():
            seq_rows.append(sequence_rows(name, seq, seg[name], kind, real[name] if kind == "shuffled" else None))
            for alphabet in alphabets:
                class_rows.append({"set": kind, "domain_id": name, "alphabet": alphabet,
                                   **class_stats(class_sequence(seq, alphabet))})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seq_df = pl.DataFrame(seq_rows, infer_schema_length=None).sort(["set", "domain_id"])
    class_df = pl.DataFrame(class_rows, infer_schema_length=None).sort(["set", "domain_id", "alphabet"])
    seq_df.write_parquet(args.out_dir / "scope40_seg_by_sequence.parquet")
    seq_df.write_csv(args.out_dir / "scope40_seg_by_sequence.tsv", separator="\t")
    class_df.write_parquet(args.out_dir / "scope40_class_complexity.parquet")
    print(f"{seq_df.height} sequence rows, {class_df.height} sequence x alphabet rows, {len(alphabets)} alphabets")


if __name__ == "__main__":
    main()
