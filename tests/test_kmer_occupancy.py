"""Cross-check the Rust k-mer occupancy counter against plain Python set counts.

Check C2: on the first 2,000 Swiss-Prot records, a Python `set` of
letter tuples must give the same n_windows and n_observed as `kmer_occupancy count`.
Two more tests use random proteins with non-standard residues, and a protein full of X,
which made an old notebook 24 curve go above 2^k. The last tests run the Python scripts
(run, merge, figures, report, Sherlock plan) on small random proteins, in a temporary folder.

Needs the release binary: cargo build --release --manifest-path tools/kmer_occupancy/Cargo.toml
"""

import hashlib
import itertools
import math
import os
import random
import re
import shutil
import subprocess
import sys
import zlib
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

SWISSPROT = Path(kmer_occupancy_run.C2_FASTA).expanduser()
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
ALPHABETS = {name: classes for name, _n, classes in read_alphabets(DEFAULT_ALPHABETS)}

# On GitHub (CI is set) a missing binary must fail the tests, not skip them.
needs_binary = pytest.mark.skipif(
    not DEFAULT_BIN.exists() and not os.environ.get("CI"),
    reason="kmer_occupancy binary not built",
)


def lab(colour):
    """The colour in CIELAB: lightness (0 to 100), green to red, blue to yellow."""
    import numpy as np
    from matplotlib.colors import to_rgb

    c = np.array(to_rgb(colour))
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    to_xyz = [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ]
    t = to_xyz @ c / [0.95047, 1.0, 1.08883]
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def colour_difference(a, b):
    """CIE76: the distance between two colours in CIELAB. About 2 can just be seen."""
    return math.dist(lab(a), lab(b))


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
    screed = pytest.importorskip("screed")
    with screed.open(str(path)) as records:
        return [r.sequence for r in itertools.islice(records, n)]


@pytest.mark.skipif(
    not SWISSPROT.exists(), reason="Swiss-Prot 2026_04 FASTA not on this machine"
)
@needs_binary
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


@needs_binary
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


@needs_binary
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


@needs_binary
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


@needs_binary
def test_expected_matches_sum_over_every_kmer():
    """The model sums over count vectors; a sum over all a^k k-mers must agree."""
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


@needs_binary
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


@needs_binary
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


@needs_binary
def test_new_alphabet_is_added_to_a_folder(tmp_path):
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    folder = tmp_path / "raw/human"
    run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
    before = (folder / "count_cys2.tsv").stat().st_mtime_ns
    more = tmp_path / "25.tsv"
    row = "new2\t2\tAC DEFGHIKLMNPQRSTVWY\n"
    more.write_text(DEFAULT_ALPHABETS.read_text() + row)
    args = ["--alphabets-file", more, "--alphabets", "cys2", "new2"]
    for _ in range(2):  # the second run must not add the row again
        assert run_db(tmp_path, "human", "R1", *args) == 0
    assert (folder / "alphabets.tsv").read_text().count(row) == 1
    assert (folder / "count_new2.tsv").exists()
    assert (folder / "count_cys2.tsv").stat().st_mtime_ns == before

    lines = (folder / "alphabets.tsv").read_text().replace(row, "")
    (folder / "alphabets.tsv").write_text(lines)
    with pytest.raises(SystemExit, match="unrecorded groups for new2"):
        run_db(tmp_path, "human", "R1", *args)
    (folder / "alphabets.tsv").unlink()
    with pytest.raises(SystemExit, match="copy that file to"):
        run_db(tmp_path, "human", "R1", *args)


@needs_binary
def test_unusable_counts_are_made_again(tmp_path, capsys):
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    folder = tmp_path / "raw/human"
    run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
    count, log = folder / "count_cys2.tsv", folder / "log_cys2.tsv"
    good = count.read_text()
    lines = good.splitlines(keepends=True)

    def again(reason):
        capsys.readouterr()
        run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
        assert reason in capsys.readouterr().out
        assert count.read_text() == good

    # empty, header only, last rows lost, cut inside a line, cut inside the last word
    for text in ["", lines[0], "".join(lines[:4]), good[:-40], good[:-5]]:
        count.write_text(text)
        again("cut short; counting again")
    count.write_text("".join(lines[:2] + lines[3:]))
    again("lacks some k; counting again")
    log.unlink()
    again("without its log")
    head, row = log.read_text().splitlines()
    assert head.endswith("\tcounting_version")
    log.write_text(f"{head}\n{row.rsplit(chr(9), 1)[0]}\t0\n")
    again("made with counting version 0")
    # logs from before the column existed are version 1, the present one
    old = "\n".join(x.rsplit("\t", 1)[0] for x in log.read_text().splitlines())
    log.write_text(old + "\n")
    again("exists, skipping")


@needs_binary
def test_windows_are_made_again_under_other_counting_rules(tmp_path, capsys):
    """A folder counted under version 0, whose rules gave one window fewer at k = 1."""
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    folder = tmp_path / "raw/human"
    run_db(tmp_path, "human", "R1", "--alphabets", "cys2")
    windows, record = folder / "windows.tsv", folder / "input.tsv"
    count, log = folder / "count_cys2.tsv", folder / "log_cys2.tsv"
    good = {f: f.read_text() for f in [windows, record, count]}
    n = next(r["value"] for r in read_tsv(windows) if r["key"] == "1")
    old = good[windows].replace(f"n_windows\t1\t{n}\n", f"n_windows\t1\t{int(n) - 1}\n")
    assert old != good[windows]
    windows.write_text(old)
    for f in [record, log]:
        head, row = f.read_text().splitlines()
        assert head.endswith("\tcounting_version")
        f.write_text(f"{head}\n{row.rsplit(chr(9), 1)[0]}\t0\n")

    capsys.readouterr()
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0
    seen = capsys.readouterr().out
    assert "windows.tsv: made with counting version 0" in seen
    assert "count_cys2.tsv: made with counting version 0" in seen
    assert {f: f.read_text() for f in good} == good

    # A record from before the column existed is version 1, the present one.
    lines = [x.rsplit("\t", 1)[0] for x in good[record].splitlines()]
    record.write_text("\n".join(lines) + "\n")
    made = windows.stat().st_mtime_ns
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0
    assert windows.stat().st_mtime_ns == made


@needs_binary
def test_failed_windows_leaves_no_label(tmp_path):
    (tmp_path / "human.fasta").write_text("")  # `windows` refuses an empty file
    with pytest.raises(subprocess.CalledProcessError):
        run_db(tmp_path, "human", "WRONG", "--alphabets", "cys2")
    write_fasta(tmp_path / "human.fasta", random_proteins(5, 50))
    assert run_db(tmp_path, "human", "R1", "--alphabets", "cys2") == 0
    assert read_tsv(tmp_path / "raw/human/input.tsv")[0]["release"] == "R1"


@needs_binary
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


@needs_binary
def test_merge_writes_nothing_when_something_is_wrong(tmp_path):
    count_all(tmp_path, ["human", "uniref50"])
    assert merge(tmp_path) == 0
    out = tmp_path / "out"
    summary = read_tsv(out / "kmer_occupancy_summary.tsv")
    assert len(summary) == 2 * len(ALPHABETS)
    status = {c["check"]: c["status"] for c in read_tsv(out / "checks.tsv")}
    assert status == {
        **dict.fromkeys(["C3", "C4", "C5", "C8", "C9", "C10"], "pass"),
        **dict.fromkeys(["C6", "C7"], "not run"),
    }
    seqs = random_proteins(20, 100)
    rows = read_tsv(out / "kmer_occupancy.tsv")
    got = {
        int(r["k"]): (int(r["n_windows"]), int(r["n_observed"]))
        for r in rows
        if r["database"] == "human" and r["alphabet"] == "dayhoff6"
    }
    ks = range(1, last_k(seqs, ALPHABETS["dayhoff6"]) + 1)
    assert got == {k: brute(seqs, ALPHABETS["dayhoff6"], k) for k in ks}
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

    count = tmp_path / "raw/uniref50/count_cys2.tsv"
    text = count.read_text()
    for cut in ["", "".join(text.splitlines(keepends=True)[:4]), text[:-5]]:
        count.write_text(cut)
        assert merge(tmp_path) == 1  # C8
        assert unchanged()
    # A finished folder further down the list is used instead of this one.
    shutil.copytree(tmp_path / "raw/uniref50", tmp_path / "raw2/uniref50")
    (tmp_path / "raw2/uniref50/count_cys2.tsv").write_text(text)
    assert merge(tmp_path, "--raw", tmp_path / "raw", tmp_path / "raw2") == 0
    assert unchanged()
    count.unlink()
    assert merge(tmp_path) == 1  # C8
    assert unchanged()
    count.write_text(text)

    # C9: other residue groups with the same number of letters, or no record of them.
    groups = tmp_path / "raw/uniref50/alphabets.tsv"
    text = groups.read_text()
    assert "C ADEF" in text
    groups.write_text(text.replace("C ADEF", "CA DEF"))
    assert merge(tmp_path) == 1
    groups.unlink()
    assert merge(tmp_path) == 1
    assert unchanged()
    groups.write_text(text)

    fewer = tmp_path / "fewer.tsv"
    fewer.write_text("".join(DEFAULT_ALPHABETS.read_text().splitlines(True)[:5]))
    with pytest.raises(SystemExit, match="cys2"):
        merge(tmp_path, "--alphabets-file", fewer)
    small = tmp_path / "small"
    small.mkdir()
    write_fasta(small / "human.fasta", seqs)
    run_db(small, "human", "R1", "--max-bits", 1000)
    raws = ["--raw", small / "raw", tmp_path / "raw"]
    with pytest.raises(SystemExit, match="memory limit stopped"):
        merge(tmp_path, *raws)
    assert unchanged()

    windows.rename(tmp_path / "windows.tsv")
    with pytest.raises(SystemExit, match="which --raw does not"):
        merge(tmp_path)
    assert unchanged()
    assert (out / "residue_counts_uniref50.tsv").exists()
    assert merge(tmp_path, "--drop-missing") == 0
    assert not (out / "residue_counts_uniref50.tsv").exists()


@needs_binary
def test_c7_compares_the_residue_counts(tmp_path, monkeypatch):
    count_all(tmp_path, ["swissprot"])
    seqs = "".join(random_proteins(20, 100)).upper()
    reference = tmp_path / "reference.csv"
    monkeypatch.setattr(kmer_occupancy_merge, "C7_RELEASE", "R1")
    monkeypatch.setattr(kmer_occupancy_merge, "C7_SOURCE", str(reference))
    for off_by, code in [(1, 1), (0, 0)]:
        rows = [f"{c},{seqs.count(c) + off_by * (c == 'W')}" for c in sorted(STANDARD)]
        reference.write_text("residue,count\n" + "\n".join(rows) + "\n")
        assert merge(tmp_path) == code
        assert (tmp_path / "out/checks.tsv").exists() == (code == 0)


def test_c7_reference_is_the_committed_release():
    """The committed reference table, label and Swiss-Prot counts belong together."""
    source = REPO / kmer_occupancy_merge.C7_SOURCE
    release = kmer_occupancy_merge.C7_RELEASE
    assert release in source.name
    results = REPO / "results/kmer_occupancy"
    assert read_tsv(results / "raw/swissprot/input.tsv")[0]["release"] == release
    lines = source.read_text().split()
    assert lines[0] == "residue,count"
    reference = dict(x.split(",") for x in lines[1:])
    rows = read_tsv(results / "residue_counts_swissprot.tsv")
    assert reference == {r["residue"]: r["count"] for r in rows}
    assert set(reference) == STANDARD


@needs_binary
def test_merge_refuses_mixed_releases(tmp_path):
    for db, release in [("human", "R1"), ("uniref50", "R2")]:
        write_fasta(tmp_path / f"{db}.fasta", random_proteins(20, 100))
        run_db(tmp_path, db, release)
    assert merge(tmp_path) == 1
    assert not (tmp_path / "out/kmer_occupancy.tsv").exists()
    assert merge(tmp_path, "--allow-mixed-releases") == 0
    c10 = [c for c in read_tsv(tmp_path / "out/checks.tsv") if c["check"] == "C10"]
    assert (c10[0]["status"], c10[0]["detail"]) == (
        "mixed, allowed",
        "human R1, uniref50 R2",
    )


@needs_binary
def test_numpy_check_of_the_nullpeptides(tmp_path, capsys):
    pytest.importorskip("numpy")
    pytest.importorskip("screed")
    pytest.importorskip("pandas")
    import kmer_occupancy_check_nullpeptides as check
    import kmer_occupancy_report

    count_all(tmp_path, ["human", "swissprot"])
    assert merge(tmp_path) == 0
    fasta, out = tmp_path / "human.fasta", tmp_path / "out/nullpeptides_numpy_check.tsv"
    results = ["--results", str(tmp_path / "out")]
    args = ["--fasta", f"human={fasta}", *results]
    assert (
        check.main(["--fasta", f"swissprot={tmp_path / 'swissprot.fasta'}", *results])
        == 0
    )
    assert check.main([*args, "--threads", "0"]) == 0  # keeps the Swiss-Prot rows
    n = len(ALPHABETS)
    assert [r["database"] for r in read_tsv(out)] == ["human"] * n + ["swissprot"] * n
    for bad in ["human", f"uniref50={fasta}", "human=/no/such/file"]:
        with pytest.raises(SystemExit) as e:
            check.main(["--fasta", bad, *results])
        assert e.value.code == 2

    def report():
        where = ["--raw", str(tmp_path / "raw"), "--figures", str(tmp_path / "figures")]
        kmer_occupancy_report.main([*results, *where])
        return (tmp_path / "out/REPORT.md").read_text()

    text, full = report(), out.read_text()
    assert f"human ({n} of {n} alphabets) and swissprot ({n} of {n} alphabets)" in text
    assert f"equal the tables in {2 * n} of {2 * n} cases" in text
    lines = full.splitlines()
    wrong = lines[1].split("\t")
    wrong[check.COLUMNS.index("n_nullpeptides")] = "1000000000"
    other_k = lines[2].split("\t")
    other_k[check.COLUMNS.index("k")] = "1"
    changed = [lines[0], "\t".join(wrong), "\t".join(other_k), lines[3]]
    out.write_text("\n".join(changed) + "\n")
    text = report()
    assert f"covers human (2 of {n} alphabets), at" in text
    assert "equal the tables in 1 of 2 cases" in text
    assert "no numpy count of the present files of swissprot" in text
    out.write_text(full)

    rows = [r for r in read_tsv(out) if r["database"] == "human"]
    seqs = [s.upper() for s in random_proteins(20, 100)]
    for r in rows:
        assert int(r["n_nullpeptides"]) > 0
        groups, k = ALPHABETS[r["alphabet"]].split(), int(r["k"])
        n_windows, n_observed = brute(seqs, ALPHABETS[r["alphabet"]], k)
        assert int(r["n_windows"]) == n_windows
        assert int(r["n_nullpeptides"]) == len(groups) ** k - n_observed
        to_first = {aa: g[0] for g in groups for aa in g}
        spelled = {"".join(to_first.get(c, "*") for c in s) for s in seqs}
        assert len(r["first_nullpeptides"].split()) == min(20, int(r["n_nullpeptides"]))
        for word in r["first_nullpeptides"].split():
            assert len(word) == k and not any(word in s for s in spelled)
    # One protein fewer: the counts no longer equal the tables.
    write_fasta(fasta, random_proteins(20, 100)[1:])
    assert check.main(args) == 1
    assert out.read_text() == full


def test_old_names_are_refused_only_where_they_are_read(tmp_path):
    """The printed commands repair a folder, and never replace a newer table."""
    refuse = kmer_occupancy_run.refuse_old_names
    folder = tmp_path / "a folder"
    folder.mkdir()
    new, old = (folder / f"{w}s_numpy_check.tsv" for w in ("nullpeptide", "nullomer"))
    old.write_text("n_nullomers\nnullomer\n")
    refuse(folder)  # not a table that this caller reads
    with pytest.raises(SystemExit) as stop:
        refuse(folder, [new.name])
    commands = [x for x in str(stop.value).splitlines() if x.startswith("    ")]
    subprocess.run("\n".join(commands), shell=True, check=True)
    assert [x.name for x in folder.iterdir()] == [new.name]
    assert new.read_text() == "n_nullpeptides\nnullomer\n"
    old.write_text("n_nullomers\n")
    refuse(folder, [new.name])  # the newer table is there, so the old one is not read


def test_scripts_refuse_the_old_names_of_the_tables_they_read(tmp_path):
    for module in ("pandas", "matplotlib", "seaborn", "numpy", "screed"):
        pytest.importorskip(module)
    import kmer_occupancy_check_nullpeptides as check
    import kmer_occupancy_figures as figures
    import kmer_occupancy_report as report

    fasta = tmp_path / "human.fasta"
    write_fasta(fasta, random_proteins(20, 100))
    tables, numpy_check, change = (
        list(kmer_occupancy_run.TABLES),
        "nullpeptides_numpy_check.tsv",
        "change_from_last_release.tsv",
    )
    for script, names, args in (
        (figures, tables, ["--figures", str(tmp_path)]),
        (check, [*tables, numpy_check], ["--fasta", f"human={fasta}"]),
        (report, [*tables, numpy_check, change], ["--figures", str(tmp_path)]),
    ):
        for name in names:
            folder = tmp_path / f"{script.__name__}_{name}"
            folder.mkdir()
            old = folder / name.replace("nullpeptide", "nullomer")
            old.write_text("database\tn_nullomers\n")
            with pytest.raises(SystemExit, match="before PR 287"):
                script.main([*args, "--results", str(folder)])
            assert [x.name for x in folder.iterdir()] == [old.name]


def plot_folder(tmp_path, first_column):
    """The two scripts that draw the counts, with a table of our own and no other table."""
    for folder in ("scripts", "notebooks", "tables"):
        (tmp_path / folder).mkdir()
    for f in ("plot_suppfig1_24.py", "plot_suppfig1_l.py", "share_colours.py"):
        shutil.copy(REPO / "scripts" / f, tmp_path / "scripts")
    for f in (
        "hp_conservation_utils.py",
        "figure_utils.py",
        "pubfig.py",
        "nature.mplstyle",
    ):
        shutil.copy(REPO / "notebooks" / f, tmp_path / "notebooks")
    table = tmp_path / "tables/suppfig1_kmer_occupancy.tsv"
    table.write_text(f"alphabet\t{first_column}\n")
    return tmp_path


def test_plot_scripts_refuse_the_old_column_name(tmp_path, monkeypatch):
    for module in ("polars", "matplotlib", "seaborn"):
        pytest.importorskip(module)
    import plot_suppfig1_24

    message = "has no column k_first_nullpeptide"
    folder = plot_folder(tmp_path, "k_first_nullomer")
    old = folder / "tables/suppfig1_kmer_occupancy.tsv"
    monkeypatch.setattr(plot_suppfig1_24, "OCCUPANCY", old)
    with pytest.raises(SystemExit, match=message):
        plot_suppfig1_24.draw_databases(None, [], [], [])
    # The first table each script needs is the counts, so nothing is written before the stop.
    for name in ("plot_suppfig1_24.py", "plot_suppfig1_l.py"):
        script = [sys.executable, str(folder / "scripts" / name)]
        run = subprocess.run(script, capture_output=True, text=True)
        assert run.returncode and message in run.stderr, f"{name}: {run.stderr[-500:]}"


def test_figures_are_not_saved_with_matplotlib_3_9(tmp_path, monkeypatch):
    for module in ("polars", "matplotlib", "seaborn"):
        pytest.importorskip(module)
    import matplotlib
    import plot_suppfig1_24

    monkeypatch.setattr(matplotlib, "__version__", "3.9.4")
    monkeypatch.setattr(
        plot_suppfig1_24, "check_fonts", lambda: None
    )  # no Arial on GitHub
    fig = matplotlib.figure.Figure()
    with pytest.raises(SystemExit, match="needs matplotlib 3.10"):
        plot_suppfig1_24.save(fig, tmp_path / "x")
    assert not list(tmp_path.iterdir())


def test_committed_drawings_do_not_say_nullomer():
    drawings = sorted((REPO / "figures").glob("kmer_occupancy_*.svg"))
    assert len(drawings) == 3
    assert not [x.name for x in drawings if "nullomer" in x.read_text(encoding="utf-8")]


def pdf_words(path):
    """The text matplotlib wrote in a PDF: two bytes a letter, with spacing numbers between."""
    text = b""
    for part in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", path.read_bytes(), re.S):
        try:
            part = zlib.decompress(part)
        except zlib.error:
            continue
        for shown in re.findall(rb"\[(.*?)\] TJ", part, re.S):
            text += b"".join(re.findall(rb"\(((?:\\.|[^\\)])*)\)", shown, re.S)) + b"\n"
    return text.replace(b"\0", b"").decode("latin-1")


def test_committed_pdfs_say_nullpeptide():
    pdfs = sorted((REPO / "figures").glob("kmer_occupancy_*.pdf"))
    assert len(pdfs) == 3
    texts = {p.name: pdf_words(p) for p in pdfs}
    assert all("k-mer" in t for t in texts.values())
    assert not [name for name, t in texts.items() if "nullomer" in t]
    # the curves have no key with this word
    assert sum("nullpeptide" in t for t in texts.values()) == 2


def test_change_file_and_its_sentence(tmp_path, capsys):
    """The file compares every k value, and the report quotes it only for the present tables."""
    pytest.importorskip("pandas")
    import kmer_occupancy_change
    import kmer_occupancy_report
    import pandas as pd

    old, new = tmp_path / "old", tmp_path / "new"
    names = ["kmer_occupancy.tsv", "kmer_occupancy_summary.tsv"]
    for folder in (old, new):
        folder.mkdir()
        for name in names:
            shutil.copy(REPO / "results/kmer_occupancy" / name, folder)
    with pytest.raises(SystemExit, match="no database changed"):
        kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
    row = next(
        r
        for r in read_tsv(new / names[1])
        if r["database"] == "human" and r["alphabet"] == "protein20"
    )
    k = row["k_first_nullpeptide"]
    later = str(int(k) + 1)
    for name in names:
        good = (old / name).read_text()
        (old / name).write_text(good.replace("nullpeptide", "nullomer"))
        for script in (kmer_occupancy_change, kmer_occupancy_report):
            args = ["--old", str(new)] if script is kmer_occupancy_change else []
            with pytest.raises(SystemExit, match=rf"(?s)before PR 287.*{name}"):
                script.main([*args, "--results", str(old)])
        (old / name).write_text("# a note\n" + good.replace("nullpeptide", "nullomer"))
        with pytest.raises(SystemExit, match=rf"(?s)before PR 287.*{name}") as stop:
            kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
        # The printed command changes the header and leaves the note.
        command = next(x for x in str(stop.value).splitlines() if "perl" in x)
        subprocess.run(command, shell=True, check=True)
        assert (old / name).read_text() == "# a note\n" + good
        # Renamed only in part: every column name is looked at, not the first alone.
        half = good.replace("nullpeptides_random", "nullomers_random")
        half = half.replace("nullpeptide_random", "nullomer_random")
        (old / name).write_text(half)
        with pytest.raises(SystemExit, match=rf"(?s)before PR 287.*{name}"):
            kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
        (old / name).write_text("")  # what a failed `git show` leaves
        with pytest.raises(SystemExit, match=f"{name} has no rows"):
            kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
        (old / name).write_text(good[: len(good) // 2].rsplit("\t", 3)[0])
        with pytest.raises(SystemExit, match=f"{name} has a row that is cut short"):
            kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
        (old / name).write_text("".join(good.splitlines(True)[:1]) + good[-9:-1])
        with pytest.raises(SystemExit, match=f"{name} has a row that is cut short"):
            kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
        (old / name).write_text(good)
    whole = (old / names[1]).read_text()
    (old / names[1]).write_text("".join(whole.splitlines(True)[:31]))
    with pytest.raises(SystemExit, match="only one of the two tables has"):
        kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
    (old / names[1]).write_text(whole)
    whole = (old / names[0]).read_text()
    (old / names[0]).write_text("".join(whole.splitlines(True)[:60]))
    with pytest.raises(SystemExit, match="only one of the two tables has"):
        kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
    (old / names[0]).write_text(
        re.sub(rf"(?m)^human\t.*\tprotein20\t20\t{k}\t.*\n", "", whole)
    )
    with pytest.raises(SystemExit, match=f"has no row for human protein20 at k = {k}"):
        kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
    (old / names[0]).write_text(whole)
    now = next(r["database_release"] for r in read_tsv(new / names[0]))
    text = (old / names[0]).read_text()
    text = re.sub(rf"(?m)^human\t{now}", "human\tR0", text)
    # The old count differs, so reading it from the wrong folder is noticed.
    cells = rf"(?m)^(human\tR0\tprotein20\t20\t{later}(?:\t\d+){{3}}\t)\d+"
    text, n = re.subn(cells, r"\g<1>7", text)
    assert n == 1
    (old / names[0]).write_text(text)
    text = (old / names[1]).read_text()
    (old / names[1]).write_text(
        text.replace(f"human\tprotein20\t20\t{k}\t", f"human\tprotein20\t20\t{later}\t")
    )
    kept = {name: (old / name).read_text() for name in names}
    for name in names:
        lines = kept[name].splitlines(True)
        fewer = [x for x in lines if not re.match(r"human\t(R0\t)?protein20\t", x)]
        assert len(fewer) < len(lines)
        (old / name).write_text("".join(fewer))
    with pytest.raises(SystemExit, match="has no protein20 for human"):
        kmer_occupancy_change.main(["--old", str(old), "--results", str(new)])
    for name in names:
        (old / name).write_text(kept[name])
    assert kmer_occupancy_change.main(["--old", str(old), "--results", str(new)]) == 0
    change = read_tsv(new / "change_from_last_release.tsv")
    assert {r["database"] for r in change} == {"human"} and len(change) == len(
        ALPHABETS
    )
    table, summ = (pd.read_csv(new / name, sep="\t") for name in names)

    def said(release):
        out = []
        release = dict.fromkeys(kmer_occupancy_run.DATABASES, release)
        kmer_occupancy_report.change_section(out.append, change, summ, table, release)
        return out

    assert len(said(now)) == 1 and (
        f"k values of section 2 changed in protein20 (k_first_nullpeptide {later} to {k})."
        in said(now)[0]
    )
    counts = {
        r["k"]: int(r["n_nullpeptides"])
        for r in read_tsv(new / names[0])
        if (r["database"], r["alphabet"]) == ("human", "protein20")
    }
    phrase = f"protein20 (7 at k = {later} to {counts[k]:,} at k = {k})"
    assert phrase in said(now)[0]
    capsys.readouterr()
    assert said("R1") == []
    out = capsys.readouterr().out
    assert "the rows of human in change_from_last_release.tsv are not those" in out
    assert "has no rows for swissprot, uniref50, uniref90 and uniref100" in out
    whole = change
    change = whole[1:]  # an alphabet is missing
    assert said(now) == []
    for column in ("k_half_occupancy_new", "n_nullpeptides_new"):
        change = [{**whole[0], column: "1"}, *whole[1:]]
        assert said(now) == [], column
    change = whole
    change[0]["n_nullpeptides_old"] = str(counts[k])  # the k moved, the number did not
    same = f"is the same in protein20 ({counts[k]:,} at k = {later} and {counts[k]:,} at k = {k})."
    assert same in said(now)[0] and "with one changed in" not in said(now)[0]
    change[0]["n_nullpeptides_old"] = "NA"  # the old count stopped before a nullpeptide
    assert "(none found to " in said(now)[0]


@pytest.mark.parametrize(
    "databases, more",
    [
        (["human"], []),
        (["swissprot", "uniref50"], []),
        (["uniref90", "uniref100"], []),
        (["human", "uniref100"], []),
        (["uniref50", "uniref90", "uniref100"], []),
        # Every count stops early at the memory limit, so some k values are NA.
        (["human", "swissprot", "uniref50", "uniref90", "uniref100"], [1000]),
    ],
)
@needs_binary
def test_figures_and_report_with_some_databases(tmp_path, databases, more, monkeypatch):
    pytest.importorskip("pandas")
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")
    import kmer_occupancy_figures
    import kmer_occupancy_report

    count_all(tmp_path, databases, *(["--max-bits", more[0]] if more else []))
    assert merge(tmp_path) == 0
    figures = tmp_path / "figures"
    where = ["--results", str(tmp_path / "out"), "--figures", str(figures)]
    where_raw = where + ["--raw", str(tmp_path / "raw")]
    kmer_occupancy_report.main(where_raw)
    assert "| Figures | missing:" in (tmp_path / "out/REPORT.md").read_text()
    # The script sets both of these; monkeypatch and rc_context put them back.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    with matplotlib.rc_context():
        kmer_occupancy_figures.main(where)
    kmer_occupancy_report.main(where_raw)

    report = (tmp_path / "out/REPORT.md").read_text()
    for db in databases:
        assert f"- {db}: {len(ALPHABETS)} count runs" in report
    # Releases come from the tables, here R1, and these counts are from no known job.
    assert not re.search(r"\d{4}_\d\d\)", report)
    assert "56836062" not in report and "Stanford" not in report
    assert "no record of which job or computer" in report
    assert f"counted {databases[0]}" in report
    assert "| Figures | drawn" in report
    has_compare = bool({"human", "swissprot", "uniref50"} & set(databases))
    assert ("kmer_occupancy_compare_databases.png" in report) == has_compare
    assert "is the same" not in report and "residue counts of" not in report
    curves = (figures / "kmer_occupancy_curves.caption.md").read_text()
    assert ("memory limit" in curves) == bool(more)
    if more:  # "These" must follow the sentence about where the lines stop
        assert "larger k were not counted. These stop earlier" in curves
    # The caption explains UniRef100's wide line if, and only if, the figure has one.
    colours, width = kmer_occupancy_figures.COLOUR, kmer_occupancy_figures.WIDTH
    # The random-letters lines are the palest, so they are the hardest to tell apart. The
    # three blues used before were 9 apart here; the present colours are at least 24 apart.
    dashed = {
        d: kmer_occupancy_figures.pale(c, kmer_occupancy_figures.WHITE.get(d, 0.35))
        for d, c in colours.items()
    }
    for a, b in itertools.combinations(colours, 2):
        assert colour_difference(dashed[a], dashed[b]) > 20, (a, b)
        assert colour_difference(colours[a], colours[b]) > 30, (a, b)
    # Red-green colour-blind readers tell these two apart by lightness only.
    assert abs(lab(dashed["uniref100"])[0] - lab(colours["uniref90"])[0]) > 10
    svg = (figures / "kmer_occupancy_curves.svg").read_text().lower()
    any_wide = rf"stroke-width: {width['uniref100']:g}(?![\d.])"
    wide = f"stroke: {colours['uniref100']}; {any_wide}".lower()
    both = {"uniref90", "uniref100"} <= set(databases)
    # One wide line per panel and one in the key, all of them UniRef100's.
    n_wide = len(ALPHABETS) + 1 if both else 0
    assert len(re.findall(wide, svg)) == len(re.findall(any_wide, svg)) == n_wide
    assert ("UniRef100's solid line is the widest" in curves) == both
    # In each panel, UniRef100's line comes before, so under, the other databases' lines.
    if both:
        others = [
            f"stroke: {colours[d]};".lower() for d in databases if d != "uniref100"
        ]
        panels = [p for p in svg.split('<g id="axes_')[1:] if re.search(wide, p)]
        assert len(panels) == len(ALPHABETS)
        for panel in panels:
            assert all(re.search(wide, panel).start() < panel.index(o) for o in others)
        table = read_tsv(tmp_path / "out/kmer_occupancy.tsv")
        y = {
            (r["database"], r["alphabet"], r["k"]): float(r["occupancy"]) for r in table
        }
        gaps = [
            100 * (v - y["uniref90", a, k])
            for (d, a, k), v in y.items()
            if d == "uniref100" and ("uniref90", a, k) in y
        ]
        close = min(gaps) >= 0 and max(gaps) <= 5
        assert ("percentage points lower" in curves) == close
    compared = [d for d in kmer_occupancy_run.COMPARE if d in databases]
    if len(compared) > 1:  # the caption names the databases in the order they are drawn
        svg = (figures / "kmer_occupancy_compare_databases.svg").read_text().lower()

        def first_y(db):  # y grows downwards in an SVG
            line = rf'd="m [\d.]+ ([\d.]+) [^"]*"[^>]*stroke: {colours[db].lower()};'
            return float(re.search(line, svg)[1])

        names = [kmer_occupancy_figures.LABEL[d] for d in sorted(compared, key=first_y)]
        caption = (figures / "kmer_occupancy_compare_databases.caption.md").read_text()
        order = caption.split("from top to bottom ")[1].split(". Open circle")[0]
        assert re.split(", and |, | and ", order) == names
    texts = [report] + [f.read_text() for f in figures.glob("*.caption.md")]
    for text in texts:
        assert "hydrophobic (AFGILMPVWY)" in text
        assert "nan" not in text and "k = NA" not in text and "k = not" not in text
    n_na = sum(
        r[c] == "NA"
        for r in read_tsv(tmp_path / "out/kmer_occupancy_summary.tsv")
        for c in r
        if c.startswith("k_")
    )
    assert bool(n_na) == bool(more)
    assert f"databases counted: {n_na}." in report
    drawn = {f.stem for f in figures.glob("*.png")}
    captions = {f.name[: -len(".caption.md")] for f in figures.glob("*.caption.md")}
    assert drawn == captions
    for f in figures.glob("*.caption.md"):
        assert len(f.read_text()) > 200, f


@needs_binary
def test_report_stops_when_the_tables_are_not_from_the_raw_folder(tmp_path):
    pytest.importorskip("pandas")
    import kmer_occupancy_report

    fasta = tmp_path / "human.fasta"
    write_fasta(fasta, random_proteins(20, 100))
    run_db(tmp_path, "human", "2026.10")  # a label that looks like a number
    assert merge(tmp_path) == 0
    args = ["--results", tmp_path / "out", "--raw", tmp_path / "raw"]
    args = [str(a) for a in args + ["--figures", tmp_path / "figures"]]
    kmer_occupancy_report.main(args)
    before = (tmp_path / "out/REPORT.md").read_text()
    assert "2026.10" in before

    shutil.rmtree(tmp_path / "raw")
    write_fasta(fasta, random_proteins(21, 100))
    run_db(tmp_path, "human", "2026.10")
    with pytest.raises(SystemExit, match="merge.py again"):
        kmer_occupancy_report.main(args)
    assert merge(tmp_path) == 0  # now only the missing log is wrong
    (tmp_path / "raw/human/log_cys2.tsv").unlink()
    with pytest.raises(SystemExit, match="cys2 is without its log"):
        kmer_occupancy_report.main(args)
    assert (tmp_path / "out/REPORT.md").read_text() == before


def test_committed_report_is_what_the_script_writes(tmp_path):
    """REPORT.md and the captions are the script's output for the committed tables."""
    pytest.importorskip("pandas")
    import kmer_occupancy_report

    results = REPO / "results/kmer_occupancy"
    for f in results.glob("*.tsv"):
        shutil.copy(f, tmp_path)
    captions = sorted((REPO / "figures").glob("kmer_occupancy_*.caption.md"))
    assert len(captions) == 3
    for f in captions:  # the report looks for the drawn figures
        shutil.copy(f.with_name(f.name.replace(".caption.md", ".png")), tmp_path)
    where = ["--results", tmp_path, "--raw", results / "raw", "--figures", tmp_path]
    kmer_occupancy_report.main([str(a) for a in where])
    for f in [results / "REPORT.md", *captions]:
        again = (tmp_path / f.name).read_text(encoding="utf-8")
        assert again == f.read_text(encoding="utf-8"), f"{f.name}: run the script again"


def test_report_compares_with_the_present_residue_counts():
    """The sums typed into the report are those of the committed files."""
    pytest.importorskip("pandas")
    import kmer_occupancy_report

    for db, digest in kmer_occupancy_report.COMPARED.items():
        path = REPO / f"results/kmer_occupancy/residue_counts_{db}.tsv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, (
            f"{db} was recounted. Compare it by hand with docs/figure1b/counts/ again, then "
            "change COMPARED and the date and commit in the report's sentence, or delete the entry"
        )
    raw = REPO / "results/kmer_occupancy/raw"
    for db, digest in kmer_occupancy_report.COMPARED_FASTA.items():
        assert read_tsv(raw / db / "input.tsv")[0]["sha256"] == digest, db
    for db, digest in kmer_occupancy_report.RUN_LOG.items():
        assert (
            kmer_occupancy_report.run_log_sum(raw / db, ALPHABETS) == digest
        ), f"{db} was recounted: change RUN_LOG and the job named in the report, or delete the entry"


def test_run_log_sum_covers_every_alphabet(tmp_path):
    pytest.importorskip("pandas")
    from kmer_occupancy_report import run_log_sum

    for name in ALPHABETS:
        (tmp_path / f"log_{name}.tsv").write_text("1")
    before = run_log_sum(tmp_path, ALPHABETS)
    (tmp_path / "log_cys2.tsv").write_text("2")
    assert run_log_sum(tmp_path, ALPHABETS) != before


@needs_binary
def test_expected_refuses_k_above_64():
    cmd = [DEFAULT_BIN, "expected", "--shares", "0.5 0.5", "--n-windows", "9", "--k"]
    assert subprocess.run(cmd + ["64"], capture_output=True).returncode == 0
    for bad in ["0", "65", "1021"]:
        assert subprocess.run(cmd + [bad], capture_output=True).returncode != 0


def test_sherlock_help_is_ascii():
    """The login node's Python 3.6 may print to a terminal without UTF-8."""
    assert kmer_occupancy_sherlock.__doc__.isascii()


def test_sherlock_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("SCRATCH", raising=False)
    outdir = tmp_path / "occ"
    kmer_occupancy_sherlock.main(["submit", "--dry-run", "--outdir", str(outdir)])
    lines = capsys.readouterr().out.splitlines()
    jobs = [x for x in lines if x.startswith("+ sbatch")]
    for job in ["build", "fetch", "windows", "merge"]:
        assert any(x.startswith(f"{job}\t") for x in lines), job
    binary = f"--bin {outdir}/bin/kmer_occupancy.<occ-build>"
    assert sum(binary in x for x in jobs) == 3 + 3 * len(ALPHABETS) + 1
    # build, 3 fetch, 3 windows, 3 x 24 counts, merge
    assert len(jobs) == 1 + 3 + 3 + 3 * len(ALPHABETS) + 1
    assert all("--kill-on-invalid-dep=yes" in x and "singleton" in x for x in jobs)
    assert not any("None" in x for x in jobs)
    assert not outdir.exists()

    # The merge job would stop on another release, so nothing is submitted.
    monkeypatch.setattr(kmer_occupancy_sherlock, "RELEASE", "another_release")
    args = ["submit", "--dry-run", "--outdir", str(outdir)]
    with pytest.raises(SystemExit, match=r"human \S+, swissprot \S+ and stop"):
        kmer_occupancy_sherlock.main(args)
    assert "+ sbatch" not in capsys.readouterr().out
    kmer_occupancy_sherlock.main([*args, "--allow-mixed-releases"])
    jobs = [x for x in capsys.readouterr().out.splitlines() if x.startswith("+ sbatch")]
    assert ["--allow-mixed-releases" in x for x in jobs] == [False] * (
        len(jobs) - 1
    ) + [True]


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
