"""Cross-check the Rust k-mer occupancy counter against plain Python set counts.

Check C2: on the first 2,000 Swiss-Prot records, a Python `set` of
letter tuples must give the same n_windows and n_observed as `kmer_occupancy count`.
Two more tests use random proteins with non-standard residues, and a protein full of X,
which made an old notebook 24 curve go above 2^k. The last tests run the Python scripts
(run, merge, figures, report, Sherlock plan) on small random proteins, in a temporary folder.

Needs the release binary: cargo build --release --manifest-path tools/kmer_occupancy/Cargo.toml
"""

import gzip
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import kmer_occupancy_merge  # noqa: E402
import kmer_occupancy_run  # noqa: E402
import kmer_occupancy_sherlock  # noqa: E402
from kmer_occupancy_run import (  # noqa: E402
    DEFAULT_ALPHABETS,
    DEFAULT_BIN,
    read_alphabets,
    read_tsv,
)

SWISSPROT = Path("~/data/uniprot/uniprot_sprot.2026_03.fasta.gz").expanduser()
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
ALPHABETS = {name: classes for name, _n, classes in read_alphabets(DEFAULT_ALPHABETS)}

# On GitHub (CI is set) a missing binary must fail the tests, not skip them.
pytestmark = pytest.mark.skipif(
    not DEFAULT_BIN.exists() and not os.environ.get("CI"),
    reason="kmer_occupancy binary not built",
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


def last_k(seqs, classes):
    """The k the counter must stop at: the first k with 2 * n_windows < a^k."""
    a, k = len(classes.split()), 1
    while 2 * brute(seqs, classes, k)[0] >= a**k:
        k += 1
    return k


def random_proteins(seed, n=400):
    rng = random.Random(seed)
    chars = "ACDEFGHIKLMNPQRSTVWY" * 3 + "acdeXBZUO*-"
    return [
        "".join(rng.choice(chars) for _ in range(rng.randint(0, 120))) for _ in range(n)
    ]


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
    seqs = random_proteins(11)
    fasta = tmp_path / "random.fasta"
    write_fasta(fasta, seqs)
    for name in ["hp_lehninger2", "protein20", "cys2"]:
        rust = rust_counts(tmp_path, fasta, name)
        assert list(rust) == list(range(1, last_k(seqs, ALPHABETS[name]) + 1)), name
        for k in rust:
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
    assert list(rust) == list(range(1, last_k(seqs, ALPHABETS["hp_lehninger2"]) + 1))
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


def test_failed_count_leaves_the_earlier_output(tmp_path):
    fasta = tmp_path / "a.fasta"
    write_fasta(fasta, random_proteins(1, 20))
    rust_counts(tmp_path, fasta, "dayhoff6")
    out = tmp_path / "count_dayhoff6.tsv"
    before = out.read_text()
    write_fasta(fasta, random_proteins(2, 30))  # windows.tsv no longer fits this file
    with pytest.raises(subprocess.CalledProcessError):
        rust_counts(tmp_path, fasta, "dayhoff6")
    assert out.read_text() == before


def count_all(tmp_path, databases, *more):
    """Run the driver for every alphabet on one small FASTA per database."""
    for i, db in enumerate(databases):
        fasta = tmp_path / f"{db}.fasta"
        write_fasta(fasta, random_proteins(20, 100 * (i + 1)))
        run_db(tmp_path, db, "R1", *more)


def run_db(tmp_path, db, release, *more):
    args = ["--database", db, "--release", release, "--outdir", tmp_path / "raw"]
    args += ["--fasta", tmp_path / f"{db}.fasta", "--threads", 2, *more]
    return kmer_occupancy_run.main([str(a) for a in args])


def merge(tmp_path, *more):
    args = ["--raw", tmp_path / "raw", "--out", tmp_path / "out", *more]
    return kmer_occupancy_merge.main([str(a) for a in args])


def test_driver_stops_when_the_request_differs(tmp_path):
    fasta = tmp_path / "human.fasta"
    write_fasta(fasta, random_proteins(5, 50))
    folder = tmp_path / "raw/human"
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0
    count = (folder / "count_cys2.tsv").read_text()
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0  # reused

    with pytest.raises(SystemExit, match="release R1, not R2"):
        run_db(tmp_path, "human", "R2", "--alphabets", "cys2")
    groups = tmp_path / "groups.tsv"
    groups.write_text(DEFAULT_ALPHABETS.read_text().replace("C ADEF", "CA DEF"))
    with pytest.raises(SystemExit, match="cys2 = "):
        run_db(
            tmp_path, "human", "R1", "--alphabets", "cys2", "--alphabets-file", groups
        )
    text = fasta.read_text()
    fasta.write_text(text.replace("L", "W"))  # same size, other residues
    with pytest.raises(SystemExit, match="sha256"):
        run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
    fasta.write_text(text)
    assert (folder / "count_cys2.tsv").read_text() == count

    (folder / "windows.tsv").unlink()
    with pytest.raises(SystemExit, match="no windows.tsv"):
        run_db(tmp_path, "human", "R1", "--alphabets", "cys2")


def test_failed_windows_leaves_no_label(tmp_path):
    (tmp_path / "human.fasta").write_text("")  # `windows` refuses an empty file
    with pytest.raises(subprocess.CalledProcessError):
        run_db(tmp_path, "human", "WRONG", "--alphabets", "cys2")
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0
    assert read_tsv(tmp_path / "raw/human/input.tsv")[0]["release"] == "R1"


def test_larger_max_bits_counts_further(tmp_path):
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    count = tmp_path / "raw/human/count_cys2.tsv"
    run_db(tmp_path, "human", "R1", "--alphabets", "cys2", "--max-bits", 100)
    assert read_tsv(count)[-1]["stop_reason"] == "memory_limit"
    run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
    assert read_tsv(count)[-1]["stop_reason"] == "windows_below_half_of_possible"


def test_driver_refuses_bad_names(tmp_path):
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 5))
    for more in [["--alphabets"], ["--alphabets", "nope"]]:
        with pytest.raises(SystemExit):
            run_db(tmp_path, "human", "R1", *more)
    write_fasta(tmp_path / "swisprot.fasta", random_proteins(5, 5))
    with pytest.raises(SystemExit):
        run_db(tmp_path, "swisprot", "R1")
    assert not (tmp_path / "raw").exists()


def test_merge_writes_nothing_when_something_is_wrong(tmp_path):
    count_all(tmp_path, ["human", "uniref50"])
    assert merge(tmp_path) == 0
    out = tmp_path / "out"
    summary = read_tsv(out / "kmer_occupancy_summary.tsv")
    assert len(summary) == 2 * len(ALPHABETS)
    status = {c["check"]: c["status"] for c in read_tsv(out / "checks.tsv")}
    assert status == {
        **dict.fromkeys(["C3", "C4", "C5", "C8"], "pass"),
        **dict.fromkeys(["C6", "C7"], "not run"),
    }
    seqs = random_proteins(20, 100)
    rows = read_tsv(out / "kmer_occupancy.tsv")
    got = {
        int(r["k"]): (int(r["n_windows"]), int(r["n_observed"]))
        for r in rows
        if r["database"] == "human" and r["alphabet"] == "dayhoff6"
    }
    assert got == {k: brute(seqs, ALPHABETS["dayhoff6"], k) for k in got}
    before = {f.name: f.read_text() for f in out.iterdir()}

    def unchanged():
        return before == {f.name: f.read_text() for f in out.iterdir()}

    with pytest.raises(SystemExit, match="no counts found"):
        merge(tmp_path, "--raw", tmp_path / "typo")
    assert unchanged()

    windows = tmp_path / "raw/uniref50/windows.tsv"
    text = windows.read_text()
    lines = text.splitlines()
    i = next(i for i, x in enumerate(lines) if x.startswith("n_windows\t3\t"))
    lines[i] = "n_windows\t3\t1"
    windows.write_text("\n".join(lines) + "\n")
    assert merge(tmp_path) == 1  # C5
    assert unchanged()
    windows.write_text(text)

    (tmp_path / "raw/uniref50/count_cys2.tsv").unlink()
    assert merge(tmp_path) == 1  # C8
    assert unchanged()

    windows.rename(tmp_path / "windows.tsv")
    with pytest.raises(SystemExit, match="which --raw does not"):
        merge(tmp_path)
    assert unchanged()
    assert merge(tmp_path, "--drop-missing") == 0


@pytest.mark.parametrize(
    "databases, more",
    [
        (["human"], []),
        (["swissprot", "uniref50"], []),
        (["uniref90", "uniref100"], []),
        (["uniref50", "uniref90", "uniref100"], []),
        # Every count stops early at the memory limit, so some k values are NA.
        (["human", "swissprot", "uniref50", "uniref90", "uniref100"], [1000]),
    ],
)
def test_figures_and_report_with_some_databases(tmp_path, databases, more):
    pytest.importorskip("pandas")
    pytest.importorskip("seaborn")
    import kmer_occupancy_figures
    import kmer_occupancy_report

    count_all(tmp_path, databases, *(["--max-bits", more[0]] if more else []))
    assert merge(tmp_path) == 0
    figures = tmp_path / "figures"
    figures.mkdir()
    where = ["--results", str(tmp_path / "out"), "--figures", str(figures)]
    kmer_occupancy_figures.main(where)
    kmer_occupancy_report.main(where + ["--raw", str(tmp_path / "raw")])

    report = (tmp_path / "out/REPORT.md").read_text()
    for db in databases:
        assert f"- {db}: {len(ALPHABETS)} count runs" in report
    assert "2026_03)" not in report  # releases come from the tables, here R1
    drawn = {f.stem for f in figures.glob("*.png")}
    captions = {f.name[: -len(".caption.md")] for f in figures.glob("*.caption.md")}
    assert drawn == captions
    for f in figures.glob("*.caption.md"):
        assert len(f.read_text()) > 200, f


def test_sherlock_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("SCRATCH", raising=False)
    outdir = tmp_path / "occ"
    kmer_occupancy_sherlock.main(["submit", "--dry-run", "--outdir", str(outdir)])
    jobs = [x for x in capsys.readouterr().out.splitlines() if x.startswith("+ sbatch")]
    # build, 3 fetch, 3 windows, 3 x 24 counts, merge
    assert len(jobs) == 1 + 3 + 3 + 3 * len(ALPHABETS) + 1
    assert all("--kill-on-invalid-dep=yes" in x and "singleton" in x for x in jobs)
    assert not any("None" in x for x in jobs)
    assert not outdir.exists()


def test_sherlock_refused_job_lists_what_is_queued(tmp_path, monkeypatch, capfd):
    """A stand-in sbatch accepts two jobs, then refuses the third."""
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(
        '#!/bin/sh\necho x >> "$0.n"\nn=$(wc -l < "$0.n")\n'
        '[ "$n" -gt 2 ] && { echo "over the limit" >&2; exit 1; }\necho $((100 + n))\n'
    )
    sbatch.chmod(0o755)
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setattr(kmer_occupancy_sherlock, "SUBMITTED", [])
    with pytest.raises(SystemExit) as e:
        kmer_occupancy_sherlock.main(["submit", "--outdir", str(tmp_path / "occ")])
    assert e.value.code == 1
    seen = capfd.readouterr()
    assert "over the limit" in seen.err
    assert "scancel 101 102" in seen.out
