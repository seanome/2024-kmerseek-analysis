"""Rebuild Figure 1 in a temporary folder, compare it with the committed files, check the numbers."""
import csv
import hashlib
import math
import re
import shutil
import struct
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
# kmerseek v0.6.0, src/rust/alphabets.rs: build_hp(b"AFGILMPVWY", b"CDEHKNQRST") for hp_lehninger2.
# Written out here, not imported from figure.py, so a wrong class there cannot pass.
LEHNINGER_H, LEHNINGER_P = set("AFGILMPVWY"), set("CDEHKNQRST")


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def hp(aa):
    assert aa in LEHNINGER_H | LEHNINGER_P, aa
    return "H" if aa in LEHNINGER_H else "P"


def sha8(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()[:8]


def ceil3(x):
    """An upper bound to three decimals, rounded up so the text never understates it."""
    return f"{math.ceil(x * 1000 - 1e-9) / 1000:.3f}"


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

        # The PDF and the README preview were exported from this Illustrator SVG (figure.py without --svg-only).
        digest, source = (ROOT / "Figure1-v15-exports.txt").read_text(encoding="utf-8").split()
        assert source == "Figure1-v15-illustrator.svg"
        assert digest == hashlib.sha256(illustrator.encode("utf-8")).hexdigest(), "re-export the PDF and preview: python figure.py"
        assert (ROOT / "Figure1-v15.pdf").read_bytes().startswith(b"%PDF")
        png = (ROOT / "Figure1-v15-preview.png").read_bytes()
        width, height = struct.unpack(">II", png[16:24])
        view = re.search(r'viewBox="0 0 (\d+) (\d+)"', illustrator)
        assert (width, height) == (2400, round(2400 * int(view[2]) / int(view[1]))), (width, height)

        xml = ElementTree.parse(work / "Figure1-v15.svg")
        for letter in "ab":
            assert xml.find(f".//*[@id='panel-{letter}']") is not None
        assert xml.find(".//*[@id='panel-c']") is None  # old b-d are Supplementary Fig. 1g-i in PR 248
        motif = xml.find(".//*[@id='bh1-alignment']")
        blocks = motif.findall("{*}rect")
        assert len(blocks) == 2  # one BH1 box per protein row
        # BH1 starts at CED-9 160; the drawn columns start at the left X-drop stop, 155.
        close = lambda a, b: math.isclose(float(a), b, abs_tol=0.006)  # figure.py rounds to 2 decimals
        assert all(close(b.get("x"), 398 + 4.5 * 12.5) and close(b.get("width"), 20 * 12.5) for b in blocks)
        # Step 1 tiles: the first ten residues of each protein in Lehninger H/P.
        for name, seq in zip(["ced-9", "bcl2"], proteins):
            tiles = "".join(e.text for e in xml.find(f".//*[@id='step1-{name}']").findall(".//{*}text"))
            assert tiles == "".join(map(hp, seq[:10])), (name, tiles)

        trace = rows(work / "extension.tsv")
        for r in trace:  # every residue column is read back from the sequences and kmerseek's classes
            assert r["CED9_AA"] == proteins[0][int(r["CED9"]) - 1]
            assert r["BCL2_AA"] == proteins[1][int(r["BCL2"]) - 1]
            assert r["CED9_HP"] == hp(r["CED9_AA"]) and r["BCL2_HP"] == hp(r["BCL2_AA"])
            assert int(r["CED9"]) - int(r["BCL2"]) == 24
        assert [int(r["CED9"]) for r in trace if r["stop"] == "True"] == [155, 194]
        assert [int(r["CED9"]) for r in trace if r["seed"] == "True"] == list(range(163, 182))
        kept = [r for r in trace if r["kept"] == "True"]
        assert [int(r["BCL2"]) for r in kept] == list(range(139, 165))
        assert sum(r["CED9_HP"] == r["BCL2_HP"] for r in kept) == 24
        assert sum(r["CED9_AA"] == r["BCL2_AA"] for r in kept) == 5
        assert sum(1 if r["CED9_HP"] == r["BCL2_HP"] else -2 for r in kept) == 20

        table = rows(ROOT / "sf1_pfam_class_agreement_by_identity.csv", ",")
        by_bin = {(r["alphabet"], r["identity_bin"]): r for r in table}
        bins = [b for b in dict.fromkeys(r["identity_bin"] for r in table) if b != "all"]
        alphabets = list(dict.fromkeys(r["alphabet"] for r in table))
        assert len(bins) == 10 and len(alphabets) == 24
        values = rows(work / "Figure1-v15-values.tsv")
        assert len(values) == 24 * 10 + 4  # every line drawn in panel b, plus the four stars
        get = {(r["alphabet"], r["identity_bin"]): r for r in values}
        assert all(get[a, b]["kappa"] == by_bin[a, b]["kappa"] for a in alphabets for b in bins)
        assert get["cys2", "(0.2, 0.3]"]["n_kappa_defined"] == by_bin["cys2", "(0.2, 0.3]"]["n_kappa_defined"]
        assert get["hp_lehninger2", "CED-9 vs BCL2"]["kappa"].startswith("0.5141")
        assert get["cys2", "CED-9 vs BCL2"]["kappa"].startswith("-0.0102")
        # H/P agrees more than amino acids in every identity bin (the panel b title).
        assert all(float(by_bin["hp_lehninger2", b]["kappa"]) > float(by_bin["protein20", b]["kappa"]) for b in bins)
        # Every H/P alphabet's interval lies above Protein20's in every bin, pairs or whole families resampled.
        hps = [a for a in alphabets if a.startswith("hp_")]
        for lo, hi in [("kappa_lo", "kappa_hi"), ("kappa_family_lo", "kappa_family_hi")]:
            assert all(float(by_bin[a, b][lo]) > float(by_bin["protein20", b][hi]) for a in hps for b in bins)
        width_pairs = max(float(by_bin[a, b]["kappa_hi"]) - float(by_bin[a, b]["kappa_lo"]) for a in hps + ["protein20"] for b in bins)
        width_family = max(float(by_bin[a, b]["kappa_family_hi"]) - float(by_bin[a, b]["kappa_family_lo"]) for a in hps + ["protein20"] for b in bins)

        pair = {r["alphabet"]: r for r in rows(ROOT / "sf1_ced9_bcl2_pfam_pair.csv", ",")}
        lehn, p20 = pair["hp_lehninger2"], pair["protein20"]
        n_cols = int(lehn["n_cols"])
        cys20 = by_bin["cys2", "(0.2, 0.3]"]
        hp20 = [float(by_bin[a, "(0.2, 0.3]"]["kappa"]) for a in hps]

        # Supplementary Fig. 1g-i values (PR 248, cadcbf6e), which the Results text cites.
        ghi = {(r["panel"], r["alphabet_or_method"], r["source_or_cutoff"]): r["value"] for r in rows(ROOT / "suppfig1_ghi_values.csv", ",")}
        bits = {a: float(ghi["g", a, "Swiss-Prot 2026_03"]) for a in ("protein20", "dayhoff6", "hp_lehninger2", "cys2")}
        target = 7 * bits["protein20"]
        first_k = {a: math.ceil(target / bits[a] - 1e-9) for a in bits}  # the first whole k that reaches 7 protein20 letters
        for a, k in first_k.items():
            assert int(ghi["h", a, "first k reaching 29.18 bits"]) == k, (a, k)
        p_cys = 0.0  # the cysteine share whose Shannon entropy is Cys2's bits per letter
        lo, hi = 1e-6, 0.5
        for _ in range(60):
            p_cys = (lo + hi) / 2
            h = -(p_cys * math.log2(p_cys) + (1 - p_cys) * math.log2(1 - p_cys))
            lo, hi = (p_cys, hi) if h < bits["cys2"] else (lo, p_cys)
        decoys = {m: {k: int(ghi["i_right", m, k]) for k in ("run", "step")} for m in ("H/P", "GBMR4", "Protein20")}
        expected = 25 * 480 / 500 * 10
        assert expected == 240 and all(abs(d["step"] - expected) < abs(d["run"] - expected) for d in decoys.values())

        # The numbers the legend, Results and README quote, against the tables, each as often as the text uses it.
        quoted = {
            "caption.md": {
                "CED-9 163–181 and BCL2 139–157": 1, "CED-9 163–188 and BCL2 139–164": 1, "CED-9 160–179 and BCL2 136–155": 1,
                "24 share their H/P class": 1, "five share their amino acid": 1, "the extension adds seven more": 1,
                f"{int(by_bin['protein20', 'all']['n_pairs']):,} pairs": 1,
                f"{int(by_bin['cys2', 'all']['n_kappa_defined']):,} pairs": 1, f"{int(by_bin['cys2', 'all']['n_kappa_zero']):,}": 1,
                f"{float(p20['seqid_ali']) * 100:.1f}% identity": 1, f"{n_cols} aligned positions": 1,
                f"at most {ceil3(width_pairs)} wide": 1, f"at most {ceil3(width_family)} wide": 1,
            },
            "results.md": {
                f"{min(hp20):.3f} to {max(hp20):.3f}": 1, f"{float(by_bin['protein20', '(0.2, 0.3]']['kappa']):.3f} for amino acid": 1,
                f"{int(by_bin['protein20', '(0.2, 0.3]']['n_pairs']):,} divergent": 2,
                f"{float(lehn['kappa']):.3f} against {float(p20['kappa']):.3f}": 1,
                f"at {float(lehn['observed_agreement']) * 100:.0f}% of aligned Bcl-2 domain positions": 2,
                f"only {float(p20['seqid_ali']) * 100:.0f}% of their amino acids": 2,
                f"{round(float(lehn['observed_agreement']) * n_cols)} of {n_cols} positions": 1,
                f"against {float(lehn['chance_agreement']) * 100:.0f}% expected by chance": 1,
                f"{float(p20['seqid_ali']) * 100:.1f}% of the amino acids": 1,
                "five share their amino acid": 1, "at least 24 matching positions": 1,
                f"{int(cys20['n_pairs']) - int(cys20['n_kappa_defined']):,} pairs": 1, f"other {int(cys20['n_kappa_defined']):,} pairs": 1,
                f"{bits['hp_lehninger2']:.3f} bits per letter": 1, f"{bits['cys2']:.3f} bits per letter": 1,
                f"only {p_cys * 100:.2f}% of Swiss-Prot residues": 1, f"{target:.2f} bits": 1,
                f"{first_k['dayhoff6']} residues for Dayhoff6": 1,
                f"{first_k['hp_lehninger2']} for Lehninger H/P and {first_k['cys2']} for Cys2": 1,
                f"A {first_k['hp_lehninger2']}-residue hydrophobic–polar k-mer": 2,
                f"{(first_k['hp_lehninger2'] - 1) * bits['hp_lehninger2']:.2f} and {(first_k['cys2'] - 1) * bits['cys2']:.2f} bits": 1,
                f"the {expected:.0f} matches per alphabet": 1, "25 queries × 480 decoys": 1,
            },
            "README.md": {
                "163–181": 1, "X-drop stops at 155 and 194": 1, "CED-9 163–188 and BCL2 139–164": 1, "S = 20": 1,
                f"sha256 {sha8('sf1_pfam_class_agreement_by_identity.csv')}… and {sha8('sf1_ced9_bcl2_pfam_pair.csv')}…": 1,
                f"sha256 {sha8('suppfig1_ghi_values.csv')}…": 1,
            },
        }
        for name, phrases in quoted.items():
            text = (ROOT / name).read_text(encoding="utf-8")
            for phrase, times in phrases.items():
                assert text.count(phrase) == times, f"{name} says {phrase!r} {text.count(phrase)} times, expected {times}"
    print("Verified Figure 1 v15: SVGs and tables rebuild identically; exports, H/P classes and quoted numbers checked.")


if __name__ == "__main__":
    main()
