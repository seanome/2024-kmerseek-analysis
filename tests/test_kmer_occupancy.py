"""Cross-check the Rust k-mer occupancy counter against plain Python set counts.

Check C2 of the task prompt: on the first 2,000 Swiss-Prot records, a Python `set` of
letter tuples must give the same n_windows and n_observed as `kmer_occupancy count`.
Two more tests use random proteins with non-standard residues, and a protein full of X,
which made an old notebook 24 curve go above 2^k.

Needs the release binary: cargo build --release --manifest-path tools/kmer_occupancy/Cargo.toml
"""

import gzip
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import (
    DEFAULT_ALPHABETS,
    DEFAULT_BIN,
    read_alphabets,
)  # noqa: E402

SWISSPROT = Path("~/data/uniprot/uniprot_sprot.2026_03.fasta.gz").expanduser()
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
ALPHABETS = {name: classes for name, _n, classes in read_alphabets(DEFAULT_ALPHABETS)}

pytestmark = pytest.mark.skipif(
    not DEFAULT_BIN.exists(), reason="kmer_occupancy binary not built"
)


def letter_map(classes):
    return {aa: j for j, group in enumerate(classes.split()) for aa in group}


def brute(seqs, classes, k):
    """n_windows and n_observed with a plain set, one window at a time."""
    m = letter_map(classes)
    seen, n = set(), 0
    for s in seqs:
        s = s.upper()
        for i in range(len(s) - k + 1):
            w = s[i : i + k]
            if all(c in STANDARD for c in w):
                n += 1
                seen.add(tuple(m[c] for c in w))
    return n, len(seen)


def write_fasta(path, seqs):
    with open(path, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">r{i}\n")
            for j in range(0, len(s), 60):
                f.write(s[j : j + 60] + "\n")


def rust_counts(tmp_path, fasta, name, max_bits=1 << 30):
    windows = tmp_path / "windows.tsv"
    if not windows.exists():
        subprocess.run(
            [DEFAULT_BIN, "windows", "--fasta", fasta, "--out", windows], check=True
        )
    out = tmp_path / f"count_{name}.tsv"
    subprocess.run(
        [
            DEFAULT_BIN,
            "count",
            "--fasta",
            fasta,
            "--alphabet-name",
            name,
            "--classes",
            ALPHABETS[name],
            "--windows",
            windows,
            "--max-bits",
            str(max_bits),
            "--out",
            out,
        ],
        check=True,
        capture_output=True,
    )
    lines = out.read_text().splitlines()
    head = lines[0].split("\t")
    rows = [dict(zip(head, x.split("\t"))) for x in lines[1:]]
    return {
        int(r["k"]): (
            int(r["n_windows"]),
            int(r["n_observed"]),
            int(r["possible_kmers"]),
        )
        for r in rows
    }


def read_first_records(path, n):
    seqs, cur = [], None
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    seqs.append("".join(cur))
                    if len(seqs) == n:
                        return seqs
                cur = []
            else:
                cur.append(line.strip())
    if cur is not None:
        seqs.append("".join(cur))
    return seqs[:n]


@pytest.mark.skipif(
    not SWISSPROT.exists(), reason="Swiss-Prot 2026_03 FASTA not on this machine"
)
def test_c2_first_2000_swissprot_records(tmp_path):
    seqs = read_first_records(SWISSPROT, 2000)
    assert len(seqs) == 2000
    fasta = tmp_path / "first2000.fasta"
    write_fasta(fasta, seqs)
    for name, ks in [
        ("protein20", [1, 2, 3]),
        ("hp_lehninger2", [5, 10, 15]),
        ("dayhoff6", [3, 5, 7]),
    ]:
        rust = rust_counts(tmp_path, fasta, name)
        for k in ks:
            assert k in rust, f"{name} k={k} not counted (k_max {max(rust)})"
            assert rust[k][:2] == brute(seqs, ALPHABETS[name], k), (name, k)


def test_random_proteins_2_and_20_letters(tmp_path):
    rng = random.Random(11)
    chars = "ACDEFGHIKLMNPQRSTVWY" * 3 + "acdeXBZUO*-"
    seqs = [
        "".join(rng.choice(chars) for _ in range(rng.randint(0, 120)))
        for _ in range(400)
    ]
    fasta = tmp_path / "random.fasta"
    write_fasta(fasta, seqs)
    for name, ks in [
        ("hp_lehninger2", range(1, 16)),
        ("protein20", range(1, 5)),
        ("cys2", range(1, 16)),
    ]:
        rust = rust_counts(tmp_path, fasta, name)
        for k in ks:
            if k in rust:
                assert rust[k][:2] == brute(seqs, ALPHABETS[name], k), (name, k)
                assert rust[k][1] <= rust[k][2]


def test_x_rich_protein_never_exceeds_a_to_k(tmp_path):
    """Notebook 24 counted X as a third letter of hp, so its count went above 2^k."""
    rng = random.Random(3)
    seqs = [
        "".join(rng.choice("AFGILMPVWYCDEHKNQRSTX") for _ in range(5000))
        for _ in range(40)
    ]
    fasta = tmp_path / "xrich.fasta"
    write_fasta(fasta, seqs)
    rust = rust_counts(tmp_path, fasta, "hp_lehninger2")
    for k, (nw, obs, possible) in rust.items():
        assert possible == 2**k
        assert obs <= possible
        assert (nw, obs) == brute(seqs, ALPHABETS["hp_lehninger2"], k)


def test_expected_cli_m3():
    out = subprocess.run(
        [
            DEFAULT_BIN,
            "expected",
            "--shares",
            "0.5 0.5",
            "--k",
            "1",
            "--n-windows",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\t")
    assert abs(float(out[2]) - 1.5) < 1e-12
    assert abs(float(out[3]) - 0.5) < 1e-12


def test_expected_matches_sum_over_every_kmer():
    """The model sums over count vectors; a sum over all a^k k-mers must agree."""
    import itertools
    import math

    for shares, k, n in [
        ([0.32, 0.2, 0.08, 0.14, 0.25, 0.01], 5, 40_000),
        ([0.986, 0.014], 12, 3000),
    ]:
        s = sum(shares)
        shares = [x / s for x in shares]
        obs = null = 0.0
        for w in itertools.product(range(len(shares)), repeat=k):
            p = math.prod(shares[j] for j in w)
            miss = math.exp(n * math.log1p(-p))
            null += miss
            obs += 1 - miss
        out = subprocess.run(
            [
                DEFAULT_BIN,
                "expected",
                "--shares",
                " ".join(repr(x) for x in shares),
                "--k",
                str(k),
                "--n-windows",
                str(n),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\t")
        assert math.isclose(float(out[2]), obs, rel_tol=1e-9), (k, out, obs)
        assert math.isclose(float(out[3]), null, rel_tol=1e-9), (k, out, null)
