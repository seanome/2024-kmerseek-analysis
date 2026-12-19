"""Rebuild the draft in isolation, compare artifacts and check numerical landmarks."""
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for name in ("figure.py", "panel_b.py", "proteins.txt", "aa.tsv", "check.tsv", "decoys.tsv"):
            shutil.copy(ROOT / name, work)
        subprocess.run([sys.executable, "figure.py", "--svg-only"], cwd=work, check=True)
        for name in ("Figure1-v14.svg", "Figure1-v14-illustrator.svg", "Figure1-v14-values.tsv", "Figure1b-preview.tsv", "extension.tsv"):
            assert (work / name).read_bytes() == (ROOT / name).read_bytes(), name
        xml = ElementTree.parse(work / "Figure1-v14.svg")
        for letter in "abcd":
            assert xml.find(f".//*[@id='panel-{letter}']") is not None
        motif = xml.find(".//*[@id='bh1-alignment']")
        blocks = motif.findall("{*}rect")
        assert len(blocks) == 3
        assert all(float(b.get("x")) == 398 + 3.5 * 13.5 and float(b.get("width")) == 20 * 13.5 for b in blocks)
        trace = rows(work / "extension.tsv")
        assert [int(r["CED9"]) for r in trace if r["stop"] == "True"] == [156, 192]
        kept = [r for r in trace if r["retained"] == "True"]
        assert [int(r["BCL2"]) for r in kept] == list(range(139, 165))
        assert all(int(r["CED9"]) - int(r["BCL2"]) == 24 for r in trace)
        assert sum(1 if r["CED9_HP"] == r["BCL2_HP"] else -2 for r in kept) == 20
        bars = rows(work / "Figure1b-preview.tsv")
        assert len(bars) == 12
        assert {r["database"] for r in bars} == {"Swiss-Prot", "Human", "Uniform AA"}
        cys = next(r for r in bars if r["database"] == "Uniform AA" and r["alphabet"] == "Cys2")
        assert math.isclose(float(cys["bits_per_letter"]), 0.2863969571)
        ratios = rows(work / "Figure1-v14-values.tsv")
        assert len(ratios) == 110
        for field, expected in [("run_ratio", 6), ("ka_ratio", 14)]:
            assert sum(0.5 <= float(r[field]) <= 2 for r in ratios if float(r["cutoff"]) == 1) == expected
    print("Verified v14 SVG, three output tables and numerical checks.")


if __name__ == "__main__":
    main()
