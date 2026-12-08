"""Tests for bin/reverse_fasta.py. Run with pytest, or with plain python:

  python3 nextflow-runs/scope40-alphabet-ksize-v040/tests/test_reverse_fasta.py
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "bin" / "reverse_fasta.py"
spec = importlib.util.spec_from_file_location("reverse_fasta", SCRIPT)
reverse_fasta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reverse_fasta)

# Two real SCOPe40 domains (the second one cut short), then made-up short records.
LONG = ("slfeqlggqaavqavtaqfyaniqadatvatffngidmpnqtnktaaflcaalggpnawt"
        "grnlkevhanmgvsnaqfttvighlrsaltgagvaaalveqtvavaetvrgdvvtv")
RECORDS = [
    # 116 residues on two lines: the reverse fills line 1 with what was the end of line 2.
    ("d1dlwa_ a.1.1.1 (A:) Protozoan/bacterial hemoglobin {Ciliate [TaxId: 5885]}", LONG),
    # Exactly 60 residues: one full line and no empty second line.
    ("d2gkma_", "gllsrlrkrepisiydkiggheaievvvedffvrvladdqlsaffsgtnmsrlkgkqvef"),
    ("one_residue", "m"),
    ("two_residues", "mk"),
    ("palindrome", "acdefgfedca"),
    ("upper_and_x", "MKXXLVu"),
]


def write_input(path, width):
    with open(path, "w") as fh:
        for header, seq in RECORDS:
            fh.write(f">{header}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")


def run(tmp, width=60):
    src, dst = Path(tmp) / "in.fa", Path(tmp) / "out.fa"
    write_input(src, width)
    done = subprocess.run([sys.executable, str(SCRIPT), "--input", str(src), "--output", str(dst)],
                          capture_output=True, text=True)
    return done, dst


def test_every_sequence_is_reversed_and_every_header_kept():
    with tempfile.TemporaryDirectory() as tmp:
        done, dst = run(tmp)
        assert done.returncode == 0, done.stderr
        out = list(reverse_fasta.parse_fasta(dst))
        assert [h for h, _ in out] == [h for h, _ in RECORDS]
        for (_, seq), (_, got) in zip(RECORDS, out):
            assert got == seq[::-1]
            assert len(got) == len(seq)
            assert sorted(got) == sorted(seq)
        assert "6 sequences reversed; 2 read the same in both directions" in done.stderr


def test_multi_line_record_layout():
    with tempfile.TemporaryDirectory() as tmp:
        _, dst = run(tmp)
        lines = dst.read_text().split("\n")
        assert lines[0] == ">" + RECORDS[0][0]
        assert lines[1] == LONG[::-1][:60]
        assert lines[2] == LONG[::-1][60:]
        assert len(lines[2]) == 56
        # The 60-residue record is one line, and the next line is the next header.
        assert lines[3] == ">d2gkma_"
        assert len(lines[4]) == 60
        assert lines[5] == ">one_residue"
        assert dst.read_text().endswith("\n")
        assert "" not in lines[:-1]


def test_palindrome_and_short_records_come_back_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        _, dst = run(tmp)
        out = dict(reverse_fasta.parse_fasta(dst))
        assert out["palindrome"] == "acdefgfedca"
        assert out["one_residue"] == "m"
        assert out["two_residues"] == "km"
        assert out["upper_and_x"] == "uVLXXKM"


def test_input_line_width_does_not_change_the_output():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        _, wide = run(a, width=60)
        _, narrow = run(b, width=7)
        assert wide.read_text() == narrow.read_text()


def test_reversing_twice_gives_the_input_back():
    with tempfile.TemporaryDirectory() as tmp:
        _, once = run(tmp)
        twice = Path(tmp) / "twice.fa"
        assert reverse_fasta.main(["--input", str(once), "--output", str(twice)]) == 0
        assert list(reverse_fasta.parse_fasta(twice)) == RECORDS


def test_check_reports_a_lost_record_a_changed_length_and_a_wrong_order():
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.fa"
        bad.write_text(">a\nkm\n")
        assert reverse_fasta.check([("a", "mk"), ("b", "m")], bad) == ["2 records in, 1 out"]
        assert reverse_fasta.check([("a", "mkv")], bad) == ["a: length 3 in, 2 out"]
        assert reverse_fasta.check([("a", "km")], bad) == ["a: output is not the reverse of the input"]
        assert reverse_fasta.check([("a", "mk")], bad) == []


def test_empty_input_fails():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "empty.fa"
        src.write_text("")
        done = subprocess.run([sys.executable, str(SCRIPT), "--input", str(src),
                               "--output", str(Path(tmp) / "out.fa")], capture_output=True, text=True)
        assert done.returncode == 1
        assert "no FASTA record" in done.stderr


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
