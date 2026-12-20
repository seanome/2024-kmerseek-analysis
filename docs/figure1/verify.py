"""Rebuild Figure 1 in a temporary folder, compare it with the committed files, check the numbers."""
import csv
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

if not __debug__:
    sys.exit("Run without -O: every check in verify.py is an assert.")

ROOT = Path(__file__).resolve().parent
INPUTS = ("figure.py", "proteins.txt", "sf1_pfam_class_agreement_by_identity.csv", "sf1_ced9_bcl2_pfam_pair.csv")
OUTPUTS = ("Figure1-v15.svg", "Figure1-v15-illustrator.svg", "Figure1-v15-values.tsv", "extension.tsv")


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def rows_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    proteins = (ROOT / "proteins.txt").read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for name in INPUTS:
            shutil.copy(ROOT / name, work)
        subprocess.run([sys.executable, "figure.py", "--svg-only"], cwd=work, check=True)
        for name in OUTPUTS:
            assert (work / name).read_bytes() == (ROOT / name).read_bytes(), f"{name} differs from a fresh build"
        illustrator = (work / "Figure1-v15-illustrator.svg").read_text(encoding="utf-8")
        # Illustrator reads one font name per element: only Arial and Courier New may appear.
        fonts = set(re.findall(r'font-family="([^"]*)"', illustrator))
        assert fonts == {"Arial", "Courier New"}, fonts
        xml = ElementTree.parse(work / "Figure1-v15.svg")
        for letter in "ab":
            assert xml.find(f".//*[@id='panel-{letter}']") is not None
        assert xml.find(".//*[@id='panel-c']") is None  # old b-d moved to Supplementary Fig. 1
        motif = xml.find(".//*[@id='bh1-alignment']")
        blocks = motif.findall("{*}rect")
        assert len(blocks) == 3
        # BH1 starts at CED-9 160; the drawn columns start at the left X-drop stop, 155.
        close = lambda a, b: math.isclose(float(a), b, abs_tol=0.006)  # figure.py rounds to 2 decimals
        assert all(close(b.get("x"), 398 + 4.5 * 12.5) and close(b.get("width"), 20 * 12.5) for b in blocks)

        trace = rows(work / "extension.tsv")
        for r in trace:  # every residue column is read back from the sequences
            assert r["CED9_AA"] == proteins[0][int(r["CED9"]) - 1]
            assert r["BCL2_AA"] == proteins[1][int(r["BCL2"]) - 1]
            assert int(r["CED9"]) - int(r["BCL2"]) == 24
        assert [int(r["CED9"]) for r in trace if r["stop"] == "True"] == [155, 194]
        assert [int(r["CED9"]) for r in trace if r["seed"] == "True"] == list(range(163, 182))
        kept = [r for r in trace if r["kept"] == "True"]
        assert [int(r["BCL2"]) for r in kept] == list(range(139, 165))
        assert sum(r["CED9_HP"] == r["BCL2_HP"] for r in kept) == 24
        assert sum(r["CED9_AA"] == r["BCL2_AA"] for r in kept) == 5
        assert sum(1 if r["CED9_HP"] == r["BCL2_HP"] else -2 for r in kept) == 20

        values = rows(work / "Figure1-v15-values.tsv")
        assert len(values) == 4 * 10 + 4
        get = {(r["alphabet"], r["identity_bin"]): r for r in values}
        assert get["hp_lehninger2", "(0.2, 0.3]"]["kappa"].startswith("0.3944")
        assert get["protein20", "(0.2, 0.3]"]["kappa"].startswith("0.1988")
        assert get["hp_lehninger2", "CED-9 vs BCL2"]["kappa"].startswith("0.5141")
        assert get["cys2", "CED-9 vs BCL2"]["kappa"].startswith("-0.0102")
        # H/P agrees more than amino acids in every identity bin (the panel b title).
        bins = [b for (a, b) in get if a == "protein20" and b != "CED-9 vs BCL2"]
        assert len(bins) == 10
        assert all(float(get["hp_lehninger2", b]["kappa"]) > float(get["protein20", b]["kappa"]) for b in bins)
        # The numbers the legend, Results and README quote, against the tables.
        by_bin = {(r["alphabet"], r["identity_bin"]): r for r in rows_csv(ROOT / "sf1_pfam_class_agreement_by_identity.csv")}
        hp20 = [float(r["kappa"]) for (a, b), r in by_bin.items() if a.startswith("hp_") and b == "(0.2, 0.3]"]
        quoted = {
            "caption.md": ["CED-9 163–181 and BCL2 139–157", "CED-9 163–188 and BCL2 139–164", "24 share their H/P class",
                           "five share their amino acid", f"{int(by_bin['protein20', 'all']['n_pairs']):,} pairs",
                           f"{int(by_bin['cys2', 'all']['n_kappa_defined']):,} pairs", f"{int(by_bin['cys2', 'all']['n_kappa_zero']):,}",
                           "21.2% identity", "99 aligned positions"],
            "results.md": [f"{min(hp20):.3f} to {max(hp20):.3f}", f"{float(by_bin['protein20', '(0.2, 0.3]']['kappa']):.3f} for amino acid",
                           f"{int(by_bin['protein20', '(0.2, 0.3]']['n_pairs']):,} divergent",
                           f"{float(get['hp_lehninger2', 'CED-9 vs BCL2']['kappa']):.3f} against {float(get['protein20', 'CED-9 vs BCL2']['kappa']):.3f}",
                           "five contain identical"],
            "README.md": ["163–181", "155 and 194", "CED-9 163–188 and BCL2 139–164", "S = 20"],
        }
        for name, phrases in quoted.items():
            text = (ROOT / name).read_text(encoding="utf-8")
            for phrase in phrases:
                assert phrase in text, f"{name} no longer says {phrase!r}"
    print("Verified Figure 1 v15: SVGs and tables rebuild identically; numbers in the figure and its text checked.")


if __name__ == "__main__":
    main()
