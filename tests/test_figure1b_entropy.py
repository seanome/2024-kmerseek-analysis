"""Bits per letter (docs/figure1b; Figure 1b before Figure 1 v15) of kmerseek alphabets in five protein databases.

Covers the glue in docs/figure1b (entropy, mappings, tables, labels). The tests marked
`seqkit` run docs/figure1b/sherlock/count_residues.sbatch with bash on small FASTA files;
they need seqkit, pigz, sha256sum and GNU sort on PATH, so they run on Sherlock
(docs/figure1b/sherlock/run_count_tests.sbatch) and are skipped elsewhere.
"""

import csv
import gzip
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FIG = Path(__file__).resolve().parents[1] / "docs" / "figure1b"
sys.path.insert(0, str(FIG))

import entropy as e  # noqa: E402

SPEC_CLASSES = {
    "protein20": list("ACDEFGHIKLMNPQRSTVWY"),
    "dayhoff6": ["C", "AGPST", "DENQ", "HKR", "ILMV", "FWY"],
    "hp_lehninger2": ["AFGILMPVWY", "CDEHKNQRST"],
    "cys2": ["C", "ADEFGHIKLMNPQRSTVWY"],
}


def rows(name):
    with (FIG / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


# --- entropy -------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 6, 20])
def test_equal_classes_give_log2_n(n):
    assert e.entropy([7] * n) == pytest.approx(math.log2(n))


def test_skewed_classes_match_the_formula():
    assert e.entropy([90, 10]) == pytest.approx(-(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1)))
    assert e.entropy([90, 10]) == pytest.approx(e.binary_entropy(0.1))


def test_a_missing_class_counts_as_zero_log_zero():
    assert e.entropy([5, 0, 5]) == pytest.approx(1.0)
    assert e.entropy([10, 0]) == 0.0


@pytest.mark.parametrize("bad", [[1, -1], [1, float("nan")], [0, 0], [1, float("inf")]])
def test_invalid_counts_raise(bad):
    with pytest.raises(ValueError):
        e.entropy(bad)


# --- reading seqkit's counts ---------------------------------------------------------


def write_counts(path, counts):
    path.write_text("".join(f"{k}\t{v}\n" for k, v in counts.items()))


def good_counts():
    counts = {a: 10 for a in e.STANDARD} | {a: 0 for a in e.COUNTED_OTHER_LETTERS}
    counts["X"] = 3
    counts["other"] = 2
    counts["total_length"] = 200 + 3 + 2
    return counts


def test_letter_counts_read_back(tmp_path):
    write_counts(tmp_path / "c.tsv", good_counts())
    assert e.read_letter_counts(tmp_path / "c.tsv")["A"] == 10


def test_missing_count_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        e.read_letter_counts(tmp_path / "absent.tsv")


@pytest.mark.parametrize("change", ["unknown_symbol", "total_off", "zero_standard", "negative"])
def test_bad_count_files_raise(tmp_path, change):
    counts = good_counts()
    if change == "unknown_symbol":
        counts["!"] = 1
    elif change == "total_off":
        counts["total_length"] += 1
    elif change == "zero_standard":
        counts["total_length"] -= counts["W"]
        counts["W"] = 0
    else:
        counts["X"] = -3
        counts["total_length"] -= 6
    write_counts(tmp_path / "c.tsv", counts)
    with pytest.raises(ValueError):
        e.read_letter_counts(tmp_path / "c.tsv")


def test_duplicate_symbol_line_raises(tmp_path):
    write_counts(tmp_path / "c.tsv", good_counts())
    with (tmp_path / "c.tsv").open("a") as out:
        out.write("A\t10\n")
    with pytest.raises(ValueError):
        e.read_letter_counts(tmp_path / "c.tsv")


# --- alphabets -----------------------------------------------------------------------


def test_every_v060_alphabet_partitions_the_20_residues():
    alphabets = e.read_alphabets(FIG / "alphabets_v060.tsv")
    assert len(alphabets) == 24
    for name, classes in alphabets.items():
        assert sorted("".join(classes)) == sorted(e.STANDARD), name
        assert len(classes) == int(re.search(r"(\d+)$", name).group(1)), name


def test_figure_alphabets_are_the_ones_in_the_spec():
    alphabets = e.read_alphabets(FIG / "alphabets_v060.tsv")
    for mol, classes in SPEC_CLASSES.items():
        assert alphabets[mol] == classes


@pytest.mark.parametrize("classes", [["AC", "C" + e.STANDARD[2:]], [e.STANDARD[:-1]]])
def test_partition_check_rejects_overlap_and_gaps(classes):
    with pytest.raises(ValueError):
        e.check_partition("bad", classes)


# --- the committed tables --------------------------------------------------------------


def counts_by_dataset():
    out = {}
    for row in rows("residue_counts.tsv"):
        out.setdefault(row["dataset"], {})[row["amino_acid"]] = int(row["count"])
    return out


def test_swissprot_reproduces_notebook_363():
    sp = counts_by_dataset()["Swiss-Prot"]
    assert sum(sp.values()) == 209_008_777
    manifest = {r["dataset"]: r for r in rows("database_manifest.tsv")}
    assert int(manifest["Swiss-Prot"]["records"]) == 575_748
    bits = {(r["dataset"], r["alphabet"]): float(r["bits_per_letter"])
            for r in rows("bits_per_letter.tsv")}
    for mol, ref in e.SWISSPROT_REFERENCE["bits"].items():
        assert bits["Swiss-Prot", mol] == pytest.approx(ref, abs=5e-10)


def test_binary_alphabets_match_binary_entropy_of_one_fraction():
    bits = {(r["dataset"], r["alphabet"]): float(r["bits_per_letter"])
            for r in rows("bits_per_letter.tsv")}
    for ds, counts in counts_by_dataset().items():
        total = sum(counts.values())
        cys = counts["C"] / total
        hydrophobic = sum(counts[a] for a in "AFGILMPVWY") / total
        assert bits[ds, "cys2"] == pytest.approx(e.binary_entropy(cys), abs=1e-12)
        assert bits[ds, "hp_lehninger2"] == pytest.approx(e.binary_entropy(hydrophobic), abs=1e-12)


def test_class_probabilities_sum_to_one_and_conserve_residues():
    totals = {ds: sum(c.values()) for ds, c in counts_by_dataset().items()}
    sums: dict = {}
    for r in rows("class_frequencies.tsv"):
        key = (r["dataset"], r["alphabet"])
        n, p = sums.get(key, (0, 0.0))
        sums[key] = (n + int(r["count"]), p + float(r["probability"]))
    assert len(sums) == 5 * 24
    for (ds, _), (n, p) in sums.items():
        assert n == totals[ds]
        assert p == pytest.approx(1, abs=1e-12)


def test_bits_stay_within_their_bounds():
    bits = {(r["dataset"], r["alphabet"]): float(r["bits_per_letter"])
            for r in rows("bits_per_letter.tsv")}
    for r in rows("bits_per_letter.tsv"):
        h = float(r["bits_per_letter"])
        assert 0 <= h <= min(math.log2(int(r["n_classes"])), bits[r["dataset"], "protein20"]) + 1e-12


def test_every_dataset_names_its_release():
    manifest = rows("database_manifest.tsv")
    assert [r["dataset"] for r in manifest] == e.DATASETS
    for r in manifest:
        assert re.fullmatch(r"\d{4}_\d{2}", r["release"]), r


# --- the figure ----------------------------------------------------------------------


def test_printed_labels_match_the_tsv():
    bits = {(r["dataset"], r["alphabet"]): float(r["bits_per_letter"])
            for r in rows("bits_per_letter.tsv")}
    labels = rows("Figure1b_labels.tsv")
    assert len(labels) == 20
    for r in labels:
        value = bits[r["dataset"], r["kmerseek_moltype"]]
        assert float(r["bits_per_letter"]) == value
        assert r["printed_label"] == f"{value:.3f}"


def test_svg_has_exactly_the_20_labels_as_editable_text():
    svg = (FIG / "Figure1b_bits_per_letter_uniref_swissprot_human.svg").read_text()
    groups = re.findall(r'<g id="value-label-([^"]+)">\s*<text[^>]*>([^<]*)</text>', svg)
    assert len(groups) == 20
    printed = {f"{r['dataset']}-{r['kmerseek_moltype']}": r["printed_label"]
               for r in rows("Figure1b_labels.tsv")}
    assert {key: text.strip() for key, text in groups} == printed


def test_spread_is_range_over_swissprot_and_printed_under_each_panel():
    bits = {(r["dataset"], r["alphabet"]): float(r["bits_per_letter"])
            for r in rows("bits_per_letter.tsv")}
    spread = {r["alphabet"]: float(r["spread_fraction_of_swissprot"])
              for r in rows("alphabet_ranges.tsv")}
    for mol in spread:
        values = [bits[ds, mol] for ds in e.DATASETS]
        assert spread[mol] == pytest.approx((max(values) - min(values)) / bits["Swiss-Prot", mol])
    svg = (FIG / "Figure1b_bits_per_letter_uniref_swissprot_human.svg").read_text()
    printed = dict(re.findall(r'<g id="spread-([^"]+)">\s*<text[^>]*>([^<]*)</text>', svg))
    assert {k: v.strip() for k, v in printed.items()} == {
        "protein20": "spread 0.4%", "dayhoff6": "spread 1.8%",
        "hp_lehninger2": "spread 0.3%", "cys2": "spread 50%"}


# --- the seqkit counting job, on small files ------------------------------------------

TOOLS = ["seqkit", "pigz", "sha256sum"]
have_tools = all(shutil.which(t) for t in TOOLS) and "GNU" in subprocess.run(
    ["sort", "--version"], capture_output=True, text=True).stdout
seqkit = pytest.mark.skipif(not have_tools, reason="needs seqkit, pigz, sha256sum, GNU sort")
SCRIPT = FIG / "sherlock" / "count_residues.sbatch"


def run_count(tmp_path, fasta, regex=r"^sp[|]"):
    out = tmp_path / "out"
    env = dict(os.environ, GROUP_HOME=str(tmp_path / "nohome"))
    env.pop("L_SCRATCH_JOB", None)
    proc = subprocess.run(["bash", str(SCRIPT), "T", str(fasta), regex, str(out)],
                          capture_output=True, text=True, env=env)
    return proc, out / "T"


def gz(path, text, newline="\n"):
    with gzip.open(path, "wb") as handle:
        handle.write(text.replace("\n", newline).encode())
    return path


@seqkit
def test_multiline_lowercase_crlf_and_stops_are_counted(tmp_path):
    fasta = gz(tmp_path / "a.fa.gz",
               ">sp|P1|A\nACDE\nfghi*\n>sp|P2|B\nKLMN-X\nU\n", newline="\r\n")
    proc, out = run_count(tmp_path, fasta)
    assert proc.returncode == 0, proc.stderr
    # Read directly: this tiny file lacks most residues, which read_letter_counts refuses.
    counts = {k: int(v) for k, v in (line.split("\t") for line in
              (out / "letter_counts.tsv").read_text().split("\n") if line)}
    assert [counts[a] for a in "ACDEFGHIKLMN"] == [1] * 12
    assert counts["total_length"] == 16
    assert counts["X"] == 1 and counts["U"] == 1
    assert counts["other"] == 2  # the stop and the gap
    other = dict(line.split("\t") for line in (out / "other_symbols.tsv").read_text().split("\n") if line)
    assert other["*"] == "1" and other["-"] == "1"
    checks = dict(line.split("\t") for line in (out / "record_checks.tsv").read_text().split("\n") if line)
    assert checks["records"] == "2" and checks["headers_not_matching"] == "0"


@seqkit
def test_truncated_gzip_fails_and_leaves_no_counts(tmp_path):
    full = gz(tmp_path / "full.fa.gz", "".join(f">sp|P{i}|X\n{'ACDEFGHIKLMNPQRSTVWY' * 50}\n"
                                               for i in range(2000)))
    data = full.read_bytes()
    cut = tmp_path / "cut.fa.gz"
    cut.write_bytes(data[: len(data) // 2])
    proc, out = run_count(tmp_path, cut)
    assert proc.returncode != 0
    assert not (out / "letter_counts.tsv").exists()


@seqkit
def test_missing_input_fails(tmp_path):
    proc, out = run_count(tmp_path, tmp_path / "absent.fa.gz")
    assert proc.returncode != 0
    assert not (out / "letter_counts.tsv").exists()


@seqkit
def test_wrong_headers_and_duplicates_are_reported(tmp_path):
    fasta = gz(tmp_path / "d.fa.gz", ">sp|P1|A\nACDE\n>tr|P2|B\nACDE\n>sp|P1|A\nACDE\n")
    proc, out = run_count(tmp_path, fasta)
    assert proc.returncode == 0, proc.stderr
    checks = dict(line.split("\t") for line in (out / "record_checks.tsv").read_text().split("\n") if line)
    assert checks["headers_not_matching"] == "1"
    assert checks["duplicate_ids"] == "1"


def test_nearest_k_rounds_a_tie_to_the_even_k_and_is_at_least_1():
    assert [e.nearest_k(29.2, 1.0), e.nearest_k(7, 2.0), e.nearest_k(5, 2.0), e.nearest_k(0.1, 4.0)] == [29, 4, 2, 1]
