#!/usr/bin/env python3
"""reverse_fasta.py on small made-up FASTA files.

Checks that every header is kept as written, every sequence comes out backwards (a
sequence wrapped over several lines included), an empty sequence stays empty, and the
script exits non-zero on a file with no records. Also checks that its own read-back check
reports a changed record count, a changed length and a changed header.

Run: python tests/test_reverse_fasta.py
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "bin" / "reverse_fasta.py"
spec = importlib.util.spec_from_file_location("reverse_fasta", SCRIPT)
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)

FASTA = (
    ">d1abca_ a.1.1.1 (A:) made-up protein {Homo sapiens}\n"
    "MKVLA\n"
    "GHW\n"
    ">g1w2w.1\n"
    "ACDEFGHIKLMNPQRSTVWY\n"
    ">dempty_\n"
    ">d1palia_\n"
    "ABCBA\n"
)
WANT = [
    ("d1abca_ a.1.1.1 (A:) made-up protein {Homo sapiens}", "WHGALVKM"),
    ("g1w2w.1", "YWVTSRQPNMLKIHGFEDCA"),
    ("dempty_", ""),
    ("d1palia_", "ABCBA"),
]


def run(src, dst):
    return subprocess.run([sys.executable, str(SCRIPT), "--input", str(src), "--output", str(dst)],
                          capture_output=True, text=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, dst = tmp / "in.fa", tmp / "out.fa"
        src.write_text(FASTA)
        done = run(src, dst)
        assert done.returncode == 0, done.stderr
        got = list(rf.parse_fasta(dst))
        assert got == WANT, got
        assert "4 sequences" in done.stdout, done.stdout

        # Reversing twice gives the input back (sequences joined onto one line).
        back = tmp / "back.fa"
        assert run(dst, back).returncode == 0
        assert list(rf.parse_fasta(back)) == list(rf.parse_fasta(src))

        # No records at all: non-zero exit.
        empty = tmp / "empty.fa"
        empty.write_text("")
        done = run(empty, tmp / "empty.out.fa")
        assert done.returncode != 0 and "no records" in done.stderr, (done.returncode, done.stderr)

        # The read-back check names each kind of difference.
        fewer = tmp / "fewer.fa"
        fewer.write_text(">d1abca_ a.1.1.1 (A:) made-up protein {Homo sapiens}\nWHGALVKM\n")
        assert rf.check(src, fewer) == ["4 records in, 1 out"]
        short = tmp / "short.fa"
        short.write_text(dst.read_text().replace("WHGALVKM", "WHGALVK"))
        assert rf.check(src, short) == ["d1abca_ a.1.1.1 (A:) made-up protein {Homo sapiens}: length 8 in, 7 out"]
        renamed = tmp / "renamed.fa"
        renamed.write_text(dst.read_text().replace(">g1w2w.1", ">d1w2w.1"))
        assert rf.check(src, renamed) == ["header changed: 'g1w2w.1' -> 'd1w2w.1'"]
        unreversed = tmp / "unreversed.fa"
        unreversed.write_text(dst.read_text().replace("WHGALVKM", "MKVLAGHW"))
        assert rf.check(src, unreversed) == [
            "d1abca_ a.1.1.1 (A:) made-up protein {Homo sapiens}: output is not the input read backwards"]
    print("reverse_fasta.py: all checks passed")


if __name__ == "__main__":
    main()
