"""Bits per letter of every kmerseek v0.6.0 alphabet in five protein databases (the former Figure 1b).

Reads, for each database, the letter counts that seqkit wrote on Sherlock
(counts/<dataset>/letter_counts.tsv and its checks), and the alphabet classes read from
kmerseek v0.6.0's source (alphabets_v060.tsv). Writes, in this folder:

    database_manifest.tsv     one row per database: release, file, checksums, records,
                              residue totals, and how each was checked
    residue_counts.tsv        count and frequency of each of the 20 standard residues
    excluded_symbols.tsv      every other symbol and its count (left out of frequencies)
    class_frequencies.tsv     each class of each alphabet: residues, count, probability
    bits_per_letter.tsv       long format, full precision, every alphabet x database
    bits_per_letter_wide.tsv  the four alphabets of the former Figure 1b x five databases
    bits_per_letter_all_alphabets.tsv  all 24 alphabets x five databases, with the k whose
                              k-mer is nearest to 7 x H(Protein20, Swiss-Prot) bits
    alphabet_ranges.tsv       min, max and range over the five databases, per alphabet, and
                              the spread: range divided by the Swiss-Prot value

Bits per letter is H = -sum_j p_j log2 p_j, where p_j is the share of the 20 standard
residues that fall in class j, pooled over every sequence in the file. It is the entropy of
one encoded letter, not a search score and not a chance-match probability.

    python -I entropy.py            (from this folder, or give the folder as argument)
"""

import csv
import math
import sys
from pathlib import Path

STANDARD = "ACDEFGHIKLMNPQRSTVWY"
COUNTED_OTHER_LETTERS = "XBZJUO"  # counted one by one with seqkit -C
DATASETS = ["UniRef100", "UniRef90", "UniRef50", "Swiss-Prot", "Human"]
# The former Figure 1b's four alphabets: display name -> kmerseek moltype.
FIGURE_ALPHABETS = {
    "Protein20": "protein20",
    "Dayhoff6": "dayhoff6",
    "H/P": "hp_lehninger2",
    "Cys2": "cys2",
}
# Swiss-Prot 2026_03 values from PRs 214 and 219 (notebook 363) and the v5 figure, which
# this count must reproduce before anything is plotted.
SWISSPROT_REFERENCE = {
    "records": 575_748,
    "standard": 209_008_777,
    "bits": {"protein20": 4.168080165, "dayhoff6": 2.257671856,
             "hp_lehninger2": 0.997739770, "cys2": 0.105635619},
}
TARGET_KMER = 7  # the reference: a Protein20 7-mer in Swiss-Prot


def entropy(counts: list[float]) -> float:
    """Shannon entropy in bits of the distribution proportional to *counts* (0 log 0 = 0)."""
    if any(c < 0 or not math.isfinite(c) for c in counts):
        raise ValueError(f"counts must be finite and non-negative: {counts}")
    total = sum(counts)
    if total <= 0:
        raise ValueError("no residues")
    # fsum, because sum() of floats gives another last digit before Python 3.12
    return -math.fsum((c / total) * math.log2(c / total) for c in counts if c > 0)


def binary_entropy(p: float) -> float:
    """H(p) for a two-class letter, written out separately as a cross-check."""
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def read_alphabets(path: Path) -> dict[str, list[str]]:
    """{moltype: [class residues]} from alphabets_v060.tsv, checked to partition the 20."""
    alphabets: dict[str, list[str]] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            alphabets.setdefault(row["alphabet"], []).append(row["residues"])
    for name, classes in alphabets.items():
        check_partition(name, classes)
    return alphabets


def check_partition(name: str, classes: list[str]) -> None:
    """Raise unless every standard residue is in exactly one class and nothing else is."""
    joined = "".join(classes)
    if len(joined) != 20 or set(joined) != set(STANDARD):
        raise ValueError(f"{name} does not split the 20 residues into classes: {classes}")


def read_letter_counts(path: Path) -> dict[str, int]:
    """Read seqkit's summed letter counts; check that they add up to the total length."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: the count job did not finish")
    counts: dict[str, int] = {}
    with path.open() as handle:
        for line in handle:
            symbol, value = line.rstrip("\n").split("\t")
            if symbol in counts:
                raise ValueError(f"{path}: {symbol} appears twice")
            counts[symbol] = int(value)
    needed = set(STANDARD) | set(COUNTED_OTHER_LETTERS) | {"other", "total_length"}
    if set(counts) != needed:
        raise ValueError(f"{path}: expected symbols {sorted(needed)}, got {sorted(counts)}")
    if any(v < 0 for v in counts.values()):
        raise ValueError(f"{path}: negative count")
    parts = sum(v for k, v in counts.items() if k != "total_length")
    if parts != counts["total_length"]:
        raise ValueError(f"{path}: letters add to {parts}, total length {counts['total_length']}")
    if any(counts[a] == 0 for a in STANDARD):
        raise ValueError(f"{path}: a standard residue has count 0; incomplete input?")
    return counts


def read_two_column(path: Path) -> dict[str, str]:
    with path.open() as handle:
        return dict(line.rstrip("\n").split("\t", 1) for line in handle if line.strip())


def class_counts(residue_counts: dict[str, int], classes: list[str]) -> list[int]:
    return [sum(residue_counts[a] for a in group) for group in classes]


def nearest_k(target_bits: float, bits_per_letter: float) -> int:
    """Same rounding as ortholog_analysis_utils.ksize_for_bits_per_letter (at least 1)."""
    return max(1, round(target_bits / bits_per_letter))


def write_tsv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def fmt(x: float) -> str:
    """Full precision: repr round-trips the float exactly."""
    return repr(float(x))


def main(folder: Path) -> None:
    alphabets = read_alphabets(folder / "alphabets_v060.tsv")
    sources = {row["dataset"]: row for row in csv.DictReader(
        (folder / "sources.tsv").open(), delimiter="\t")}
    if list(sources) != DATASETS:
        raise ValueError(f"sources.tsv must list {DATASETS} in order")

    letters: dict[str, dict[str, int]] = {}
    manifest_rows, residue_rows, excluded_rows = [], [], []
    for name in DATASETS:
        d = folder / "counts" / name
        counts = read_letter_counts(d / "letter_counts.tsv")
        checks = {k: int(v) for k, v in read_two_column(d / "record_checks.tsv").items()}
        other_symbols = {k: int(v) for k, v in read_two_column(d / "other_symbols.tsv").items()}
        subset = list(csv.DictReader((d / "subset_check.tsv").open(), delimiter="\t"))
        gzip_ok = (d / "gzip_test.txt").read_text().strip() == "ok"
        sha256 = (d / "input_sha256.txt").read_text().split()[0]
        src = sources[name]
        problems = []
        if checks["headers_not_matching"]:
            problems.append(f"{checks['headers_not_matching']} headers not matching")
        if checks["duplicate_ids"]:
            problems.append(f"{checks['duplicate_ids']} duplicate IDs")
        if checks["empty_records"]:
            problems.append(f"{checks['empty_records']} empty records")
        if not gzip_ok:
            problems.append("gzip test failed")
        if not subset or not all(r["agree"] == "yes" for r in subset):
            problems.append("subset recount disagrees")
        if src["official_records"] != "NA" and int(src["official_records"]) != checks["records"]:
            problems.append(f"records {checks['records']} != official {src['official_records']}")
        if src["sha256"] != "NA" and src["sha256"] != sha256:
            problems.append("sha256 differs from the recorded download")
        # letters_outside_26 is written as other minus the non-letter count, so the sum always
        # equals 'other'; the real check is that it is 0 (both routes saw the same symbols).
        if sum(other_symbols.values()) != counts["other"]:
            problems.append("other symbols do not add up to 'other'")
        if other_symbols.get("letters_outside_26", 0) != 0:
            problems.append(f"{other_symbols['letters_outside_26']} letters outside the 26")
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))

        standard = sum(counts[a] for a in STANDARD)
        excluded = counts["total_length"] - standard
        letters[name] = counts
        manifest_rows.append([
            name, src["release"], src["release_note"], src["url"], src["file"], src["bytes"],
            src["md5"], sha256, src["last_modified"], src["date_downloaded"],
            src["sequence_policy"], checks["records"], src["official_records"],
            checks["empty_records"], checks["duplicate_ids"], checks["headers_not_matching"],
            src["header_rule"], counts["total_length"], standard, excluded,
            "ok" if gzip_ok else "FAILED", f"{len(subset)} symbols agree on first 20,000 records",
            src["counted_with"], src["reused_or_downloaded"],
        ])
        for a in STANDARD:
            residue_rows.append([name, src["release"], a, counts[a], fmt(counts[a] / standard)])
        for sym in COUNTED_OTHER_LETTERS:
            excluded_rows.append([name, src["release"], sym, counts[sym], "seqkit fx2tab -C"])
        for sym, n in sorted(other_symbols.items()):
            label = "letters outside the 26 (none expected)" if sym == "letters_outside_26" \
                else "seqkit seq -s | tr -d A-Za-z | fold -w1 | sort | uniq -c"
            excluded_rows.append([name, src["release"], sym, n, label])

    write_tsv(folder / "database_manifest.tsv", [
        "dataset", "release", "release_evidence", "url", "file", "bytes", "md5", "sha256",
        "last_modified", "date_downloaded", "sequence_policy", "records", "official_records",
        "empty_records", "duplicate_ids", "headers_not_matching", "header_rule",
        "total_residues", "standard_residues", "excluded_residues", "gzip_test",
        "subset_recount", "counted_with", "reused_or_downloaded"], manifest_rows)
    write_tsv(folder / "residue_counts.tsv",
              ["dataset", "release", "amino_acid", "count", "frequency"], residue_rows)
    write_tsv(folder / "excluded_symbols.tsv",
              ["dataset", "release", "symbol", "count", "counted_by"], excluded_rows)

    # Swiss-Prot must reproduce PRs 214/219 before anything else is written.
    sp = letters["Swiss-Prot"]
    sp_records = int(manifest_rows[DATASETS.index("Swiss-Prot")][11])
    if sp_records != SWISSPROT_REFERENCE["records"]:
        raise ValueError(f"Swiss-Prot records {sp_records}")
    if sum(sp[a] for a in STANDARD) != SWISSPROT_REFERENCE["standard"]:
        raise ValueError("Swiss-Prot standard residues differ from 209,008,777")
    for moltype, ref in SWISSPROT_REFERENCE["bits"].items():
        got = entropy(class_counts(sp, alphabets[moltype]))
        if abs(got - ref) > 5e-10:
            raise ValueError(f"Swiss-Prot {moltype}: {got} != {ref}")

    release = {n: sources[n]["release"] for n in DATASETS}
    bits: dict[tuple[str, str], float] = {}
    class_rows, long_rows = [], []
    for name in DATASETS:
        counts = letters[name]
        standard = sum(counts[a] for a in STANDARD)
        for moltype, classes in alphabets.items():
            cc = class_counts(counts, classes)
            if sum(cc) != standard:
                raise ValueError(f"{name} {moltype}: class counts lose residues")
            p = [c / standard for c in cc]
            if abs(sum(p) - 1) > 1e-12:
                raise ValueError(f"{name} {moltype}: probabilities sum to {sum(p)}")
            h = entropy(cc)
            if not (0 <= h <= min(math.log2(len(classes)), entropy(class_counts(
                    counts, alphabets["protein20"]))) + 1e-12):
                raise ValueError(f"{name} {moltype}: H = {h} out of range")
            bits[name, moltype] = h
            for i, (group, c, pj) in enumerate(zip(classes, cc, p)):
                class_rows.append([name, release[name], moltype, i, group, c, fmt(pj)])
            long_rows.append([name, release[name], moltype, len(classes), fmt(h),
                              fmt(math.log2(len(classes)))])
        # Binary alphabets, checked by the written-out formula.
        for moltype, residues in (("cys2", "C"), ("hp_lehninger2", "AFGILMPVWY")):
            p = sum(counts[a] for a in residues) / standard
            if abs(binary_entropy(p) - bits[name, moltype]) > 1e-12:
                raise ValueError(f"{name} {moltype}: binary entropy check failed")

    write_tsv(folder / "class_frequencies.tsv",
              ["dataset", "release", "alphabet", "class_index", "residues", "count",
               "probability"], class_rows)
    write_tsv(folder / "bits_per_letter.tsv",
              ["dataset", "release", "alphabet", "n_classes", "bits_per_letter",
               "max_bits_log2_n_classes"], long_rows)

    def label(n: str) -> str:
        return f"{n} ({release[n]})"

    write_tsv(folder / "bits_per_letter_wide.tsv",
              ["alphabet", "kmerseek_moltype"] + [label(n) for n in DATASETS],
              [[disp, mol] + [fmt(bits[n, mol]) for n in DATASETS]
               for disp, mol in FIGURE_ALPHABETS.items()])

    target = TARGET_KMER * bits["Swiss-Prot", "protein20"]
    all_rows = []
    for mol, classes in alphabets.items():
        all_rows.append([mol, len(classes)] + [fmt(bits[n, mol]) for n in DATASETS]
                        + [nearest_k(target, bits[n, mol]) for n in DATASETS])
    write_tsv(folder / "bits_per_letter_all_alphabets.tsv",
              ["alphabet", "n_classes"] + [f"bits_{label(n)}" for n in DATASETS]
              + [f"nearest_k_{label(n)}" for n in DATASETS], all_rows)
    (folder / "nearest_k_target.txt").write_text(
        f"target bits = {TARGET_KMER} x H(protein20, Swiss-Prot {release['Swiss-Prot']}) "
        f"= {fmt(target)}\nnearest k = max(1, round(target / bits per letter)), "
        "ties to even, as ortholog_analysis_utils.ksize_for_bits_per_letter\n")

    range_rows = []
    for mol in alphabets:
        values = {n: bits[n, mol] for n in DATASETS}
        lo = min(values, key=values.get)
        hi = max(values, key=values.get)
        spread = (values[hi] - values[lo]) / values["Swiss-Prot"]
        range_rows.append([mol, fmt(values[lo]), label(lo), fmt(values[hi]), label(hi),
                           fmt(values[hi] - values[lo]), fmt(spread)])
    # spread_fraction_of_swissprot = (highest - lowest) / the Swiss-Prot value; the figure
    # prints it as a percentage under each panel.
    write_tsv(folder / "alphabet_ranges.tsv",
              ["alphabet", "min_bits", "min_dataset", "max_bits", "max_dataset", "range_bits",
               "spread_fraction_of_swissprot"], range_rows)
    for disp, mol in FIGURE_ALPHABETS.items():
        print(disp.ljust(10), "  ".join(f"{bits[n, mol]:.9f}" for n in DATASETS))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
