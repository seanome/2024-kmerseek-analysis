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
if sys.version_info < (3, 8):
    sys.exit("Run with Python 3.8 or later: the SVG checks use ElementTree's {*} namespace wildcard.")

ROOT = Path(__file__).resolve().parent
INPUTS = ("figure.py", "proteins.txt", "sf1_pfam_class_agreement_by_identity.csv", "sf1_ced9_bcl2_pfam_pair.csv",
          "alphabets_v060.tsv", "bits_per_letter_wide.tsv")
OUTPUTS = ("Figure1-v15.svg", "Figure1-v15-illustrator.svg", "Figure1-v15-values.tsv", "extension.tsv",
           "SuppFig-alphabets.svg", "SuppFig-alphabets-illustrator.svg",
           "SuppFig-same-class.svg", "SuppFig-same-class-illustrator.svg")
# kmerseek v0.6.0, src/rust/alphabets.rs: build_hp(b"AFGILMPVWY", b"CDEHKNQRST") for hp_lehninger2.
# Written out here, not imported from figure.py, so a wrong class there cannot pass.
LEHNINGER_H, LEHNINGER_P = set("AFGILMPVWY"), set("CDEHKNQRST")
# The copied tables, by full sha256, so an edited or regenerated copy fails here and not only in the README.
SOURCES = {
    "sf1_pfam_class_agreement_by_identity.csv": "3597ccb76eb4259c3921b803b842fd371e54a70182e5dcbd55406b8eb03d69d6",  # 106cf24d:tables/
    "sf1_ced9_bcl2_pfam_pair.csv": "4484f168f3c4bda5d20aedbded382047d9f3e0b29089a2518c7e0426945b0793",  # 106cf24d:tables/
    "suppfig1_ghi_values.csv": "7d25af08b7d13aef2645a06bb039c538756c045c8d34c9611d0462b284ae9929",  # tables/, from scripts/plot_suppfig1_ghi.py (panel i: kmerseek 0.6.0)
    "suppfig1_24_values.csv": "6ff5ceeda384159d42e0694e3060a5f4268a796121c4d5f09c324e0647a95261",  # cadcbf6e:tables/
    "alphabets_v060.tsv": "f51714f69f647f53525c24802dae6b7f9cec3c8b0478e652666c47aec1c82674",  # ee533262:docs/figure1b/ (PR 257)
    "bits_per_letter_wide.tsv": "f70d1231fe452dfdcba4042a4888150145efc32a2f2a7cc0fd1781683fdeff51",  # ee533262:docs/figure1b/ (PR 257)
}
PDF_FONTS = {b"ArialMT", b"Arial-BoldMT", b"CourierNewPSMT", b"CourierNewPS-BoldMT", b"CourierNewPS-ItalicMT", b"Arial-ItalicMT"}
SANS = "Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "Liberation Mono, Courier New, monospace"
WORDS = {2: "two", 5: "five", 7: "seven", 9: "nine"}


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def hp(aa):
    assert aa in LEHNINGER_H | LEHNINGER_P, aa
    return "H" if aa in LEHNINGER_H else "P"


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def times(phrase, text):
    """How often phrase occurs as a whole: no digit, point or comma just before it, no digit just after."""
    return len(re.findall(r"(?<![\d.,])" + re.escape(phrase) + r"(?!\d)", text))


def placed(root):
    """Every element with its position offset by the translate() of the groups above it."""
    out = []

    def walk(el, dx, dy):
        m = re.match(r"translate\(([-\d.]+)[ ,]([-\d.]+)\)$", el.get("transform", ""))
        if m:
            dx, dy = dx + float(m[1]), dy + float(m[2])
        out.append((el, dx, dy))
        for child in el:
            walk(child, dx, dy)

    walk(root, 0.0, 0.0)
    return out


def ceil3(x):
    """An upper bound to three decimals, rounded up so the text never understates it."""
    return f"{math.ceil(x * 1000 - 1e-9) / 1000:.3f}"


def citations(text):
    """First citation of each lettered panel: {(figure, letter): (position in text, 40 characters around it)}.

    A range such as Fig. 1a–c counts as its first letter. A figure without a letter and a
    "[no current panel; ...]" placeholder are skipped. The S of the older "Supplementary Fig. S1a" is dropped.
    """
    text = re.sub(r"\[no current panel;[^\]]*\]", lambda m: " " * len(m[0]), text)
    first = {}
    for m in re.finditer(r"(Supplementary )?Fig\. S?(\d+)([a-z])(?![a-z])", text):
        start = max(0, (m.start() + m.end()) // 2 - 20)
        first.setdefault((f"{m[1] or ''}Fig. {m[2]}", m[3]), (m.start(), text[start:start + 40].replace("\n", " ")))
    return first


def print_citation_order(text):
    """Print where the Results first cite each panel, and an ORDER: line for each one cited too early.

    Olga's rule: panels are first cited in order. A person decides how to repair the order, so this never fails.
    """
    first = citations(text)
    print("First citation of each panel in results.md, by position in the Results text:")
    for (fig, letter), (position, around) in sorted(first.items(), key=lambda x: x[1][0]):
        print(f"  {fig + letter:<24}{position:>6}  {around}")
    for fig, letter in sorted(first):
        before = list(map(chr, range(ord("a"), ord(letter))))
        never = [e for e in before if (fig, e) not in first]
        later = [e for e in before if (fig, e) in first and first[fig, e][0] > first[fig, letter][0]]
        if never or later:
            why = [f"{fig}{', '.join(panels)} {verb[len(panels) > 1]}"
                   for panels, verb in ((never, ("is never cited", "are never cited")), (later, ("comes later", "come later"))) if panels]
            print(f"ORDER: {fig}{letter} is cited before {fig}{min(never + later)} ({'; '.join(why)})")


def main():
    proteins = (ROOT / "proteins.txt").read_text(encoding="utf-8").splitlines()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for name in INPUTS:
            shutil.copy(ROOT / name, work)
        subprocess.run([sys.executable, "figure.py", "--svg-only"], cwd=work, check=True)
        for name in OUTPUTS:
            assert (work / name).read_bytes() == (ROOT / name).read_bytes(), f"{name} differs from a fresh build"
        for name, digest in SOURCES.items():
            assert sha(name) == digest, f"{name} is not the copy of its source commit"
        svg = (work / "Figure1-v15.svg").read_text(encoding="utf-8")
        illustrator = (work / "Figure1-v15-illustrator.svg").read_text(encoding="utf-8")
        # The Illustrator copy is the main SVG with only the two font lists renamed.
        assert set(re.findall(r'font-family="([^"]*)"', svg)) == {SANS, MONO}
        assert illustrator == svg.replace(SANS, "Arial").replace(MONO, "Courier New")
        # Illustrator reads one font name per element: only Arial and Courier New may appear.
        fonts = set(re.findall(r'font-family="([^"]*)"', illustrator))
        assert fonts == {"Arial", "Courier New"}, fonts

        # The PDF and the README preview were exported from this Illustrator SVG, together, by
        # figure.py without --svg-only, which records all three hashes.
        lines = [x.split() for x in (ROOT / "Figure1-v15-exports.txt").read_text(encoding="utf-8").splitlines()]
        assert [x[1] for x in lines] == ["Figure1-v15-illustrator.svg", "Figure1-v15.pdf", "Figure1-v15-preview.png"]
        assert lines[0][0] == hashlib.sha256(illustrator.encode("utf-8")).hexdigest(), "re-export: python figure.py"
        for digest, name in lines[1:]:
            assert sha(name) == digest, f"{name} is not the file exported with this SVG: python figure.py"
        pdf = (ROOT / "Figure1-v15.pdf").read_bytes()
        assert pdf.startswith(b"%PDF")
        assert set(re.findall(rb"/BaseFont /[A-Z]{6}\+([\w-]+)", pdf)) == PDF_FONTS, "the PDF must embed Arial and Courier New only"
        png = (ROOT / "Figure1-v15-preview.png").read_bytes()
        width, height = struct.unpack(">II", png[16:24])
        view = re.search(r'viewBox="0 0 (\d+) (\d+)"', illustrator)
        assert (width, height) == (2400, round(2400 * int(view[2]) / int(view[1]))), (width, height)

        # Each supplementary figure was exported from its own Illustrator SVG, with the same check.
        for prefix in ["SuppFig-alphabets"]:
            ill = (work / f"{prefix}-illustrator.svg").read_text(encoding="utf-8")
            got = [x.split() for x in (ROOT / f"{prefix}-exports.txt").read_text(encoding="utf-8").splitlines()]
            assert [x[1] for x in got] == [f"{prefix}-illustrator.svg", f"{prefix}.pdf", f"{prefix}-preview.png"]
            assert got[0][0] == hashlib.sha256(ill.encode("utf-8")).hexdigest(), "re-export: python figure.py"
            for digest, name in got[1:]:
                assert sha(name) == digest, f"{name} is not the file exported with this SVG: python figure.py"

        xml = ElementTree.parse(work / "Figure1-v15.svg")
        # Since 2026-12-21: Figure 1 is kmerseek's steps (a), κ against identity (b) and bits per k-mer (c);
        # the supplementary SuppFig-alphabets holds only the example alphabets (its id panel-a, printed j).
        assert all(xml.find(f".//*[@id='panel-{p}']") is not None for p in "abc")
        # The figure's name is the last thing on the page, in a group of its own that nothing moves, hides or
        # covers. No other text on the three drawings names a figure.
        last = list(xml.getroot())[-1]
        assert last.attrib == {"id": "figure-name"} and len(last) == 1, last.attrib
        want = {"x": "1182", "y": "36", "font-size": "16", "font-weight": "700", "fill": "#152d40", "text-anchor": "end"}
        got = {k: value for k, value in last[0].attrib.items() if k != "font-family"}
        assert (last[0].text, got) == ("Figure 1", want), (last[0].text, got)
        words = [(f, "".join(e.itertext()))
                 for f in ("Figure1-v15.svg", "SuppFig-alphabets.svg", "SuppFig-same-class.svg")
                 for e in ElementTree.parse(work / f).iter("{http://www.w3.org/2000/svg}text")]
        names = [w for w in words if re.search(r"\bfig(ure|\.)?\s*s?\d", w[1], re.I)]
        assert names == [("Figure1-v15.svg", "Figure 1")], names
        alph = ElementTree.parse(work / "SuppFig-alphabets.svg")
        assert alph.find(".//*[@id='panel-a']") is not None and alph.find(".//*[@id='panel-b']") is None
        assert alph.find(".//*[@id='panel-c']") is None and alph.find(".//*[@id='kmerseek-row']") is None
        # Panel a: three alphabets, each a partition of the 20 amino acids, and per alphabet one dot per
        # database (UniRef50, Swiss-Prot, human, uniform) whose heights are a straight-line function of
        # the bits in bits_per_letter_wide.tsv (PR 257) or, for uniform, of the class sizes.
        groups = {}
        for r in rows(ROOT / "alphabets_v060.tsv"):
            groups.setdefault(r["alphabet"], []).append(r["residues"])
        bits = {r["kmerseek_moltype"]: r for r in rows(ROOT / "bits_per_letter_wide.tsv")}
        shown = ["protein20", "dayhoff6", "hp_lehninger2"]  # cys2 is not in panel a
        for a in shown:
            assert sorted("".join(groups[a])) == sorted("ACDEFGHIKLMNPQRSTVWY"), a
        uniform = {a: -sum(len(g) / 20 * math.log2(len(g) / 20) for g in groups[a]) for a in shown}
        assert [round(uniform[a], 3) for a in shown] == [4.322, 2.466, 1.0]
        want_b = {a: [float(bits[a][c]) for c in ("UniRef50 (2026_04)", "Swiss-Prot (2026_03)", "Human (2026_03)")] + [uniform[a]] for a in shown}
        dots = sorted((float(e.get("cx")), float(e.get("cy")), e.get("fill")) for e in alph.find(".//*[@id='panel-a']").findall(".//{*}circle"))
        assert len(dots) == 12, len(dots)
        for k, a in enumerate(shown):
            four = dots[4 * k: 4 * k + 4]
            assert {f for _, _, f in four} == {["#152d40", "#009E73", "#CC79A7"][k]}, (a, four)
            v, y = want_b[a], [cy for _, cy, _ in four]
            i, j = v.index(min(v)), v.index(max(v))
            slope = (y[j] - y[i]) / (v[j] - v[i])
            assert slope < 0 and all(abs(y[i] + slope * (q - v[i]) - cy) < 0.02 for q, cy in zip(v, y)), (a, v, y)
        motif = xml.find(".//*[@id='bh1-alignment']")
        blocks = motif.findall("{*}rect")
        assert len(blocks) == 2  # one BH1 box per protein row
        # BH1 starts at CED-9 160; the drawn columns start at the left X-drop stop, 155.
        close = lambda a, b: math.isclose(float(a), b, abs_tol=0.006)  # figure.py rounds to 2 decimals
        assert all(close(b.get("x"), 398 + 4.5 * 12.5) and close(b.get("width"), 20 * 12.5) for b in blocks)
        # Step 1 tiles: the first ten residues of each protein in Lehninger HP.
        for name, seq in zip(["ced-9", "bcl2"], proteins):
            tiles = "".join(e.text for e in xml.find(f".//*[@id='step1-{name}']").findall(".//{*}text"))
            assert tiles == "".join(map(hp, seq[:10])), (name, tiles)
            colours = [e.get("fill") for e in xml.find(f".//*[@id='step1-{name}']").findall(".//{*}rect")]
            assert colours == [{"H": "#E69F00", "P": "#56B4E9"}[c] for c in tiles], (name, colours)

        trace = rows(work / "extension.tsv")
        # Read the drawing back: step 2 rows, ticks and crosses, the score line, and the step 3 labels.
        items = placed(xml.getroot())
        # Kmerseek's steps sit in one group; its positions below are in that group's coordinates.
        row = re.match(r"translate\(0 ([\d.]+)\)$", xml.find(".//*[@id='kmerseek-row']").get("transform"))
        yc = float(row[1])
        texts = [(float(e.get("x")) + dx, float(e.get("y")) + dy - yc, e.text) for e, dx, dy in items
                 if e.tag.endswith("}text") and "rotate" not in e.get("transform", "")]
        column = lambda i: 398 + 12.5 * (i - 155)  # the step 2 grid: one residue every 12.5 units from the left stop
        for r in trace:
            x = column(int(r["CED9"]))
            drawn = {round(y): v for tx, y, v in texts if abs(tx - x) < 0.01 and 360 < y < 480}
            want = {369: r["CED9_AA"], 398: r["CED9_HP"], 440: r["BCL2_HP"], 469: r["BCL2_AA"]}
            assert all(drawn.get(y) == v for y, v in want.items()), (r["CED9"], drawn)
            assert (drawn.get(418) == "×") == (r["CED9_HP"] != r["BCL2_HP"]), ("tick or cross", r["CED9"])
        score_line = [e for e, dx, dy in items if e.tag.endswith("}polyline") and e.get("stroke-width") == "3"]
        points = [tuple(map(float, p.split(","))) for p in score_line[0].get("points").split()]
        assert len(score_line) == 1 and len(points) == len(trace)
        for (px, py), r in zip(points, trace):
            assert abs(px - column(int(r["CED9"]))) < 0.01 and abs(py - (261 - (int(r["score"]) - 8) * 10)) < 0.01, r["CED9"]
        assert [e.get("y") for e in blocks] == ["297", "397"]  # CED-9 row box, then BCL2 row box
        labels = [v for _, _, v in texts]
        for label in ["163–188", "139–164", "BH1 160–179", "BH1 136–155", "24 of 26 HP matches", "5 of 26 same amino acid", "S = 24 − 2 × 2 = 20", "3 shared 17-mers"]:
            assert labels.count(label) == 1, label
        # The score column and the stops, recomputed by walking out from the seed: +1 per HP match,
        # -2 per mismatch, stop once the score is more than 8 below the best on that side.
        by_pos = {int(r["CED9"]): r for r in trace}
        seed = [int(r["CED9"]) for r in trace if r["seed"] == "True"]
        kept_ends, stops = [], []
        for side, start in [(-1, seed[0]), (1, seed[-1])]:
            score = best = len(seed)
            end, i = start, start + side
            while True:
                r = by_pos[i]
                score += 1 if r["CED9_HP"] == r["BCL2_HP"] else -2
                assert int(r["score"]) == score, (i, r["score"], score)
                if score > best:
                    best, end = score, i
                elif best - score > 8:
                    break
                i += side
            kept_ends.append(end)
            stops.append(i)
        assert all(int(by_pos[i]["score"]) == len(seed) for i in seed)
        assert stops == [155, 194] and kept_ends == [163, 188], (stops, kept_ends)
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
        assert len(values) == 24 * 10 + 3  # every line drawn in the κ panel, plus the three stars
        get = {(r["alphabet"], r["identity_bin"]): r for r in values}
        for column_name in ["kappa", "observed_agreement", "chance_agreement", "mean_identity", "n_pairs", "n_kappa_defined", "n_kappa_zero"]:
            assert all(get[a, b][column_name] == by_bin[a, b][column_name] for a in alphabets for b in bins), column_name
        # The κ panel (Figure 1b) read back: every 10-point line is one alphabet's κ.
        ident = [float(by_bin["protein20", b]["mean_identity"]) * 100 for b in bins]
        colour = {"#152d40": "protein20", "#CC79A7": "hp_lehninger2", "#009E73": "dayhoff6"}  # cys2 is a grey line
        lines = [[tuple(map(float, q.split(","))) for q in e.get("points").split()] + [(e.get("stroke"), e.get("stroke-dasharray"))]
                 for e, dx, dy in placed(xml.getroot()) if e.tag.endswith("}polyline") and len(e.get("points").split()) == 10]
        kappa_lines = {a: [(70 + p * 4.6, 470 - (float(by_bin[a, b]["kappa"]) + 0.06) / 1.06 * 226) for p, b in zip(ident, bins)] for a in alphabets}
        close_line = lambda got, want: all(abs(u - w) < 0.006 and abs(v - z) < 0.006 for (u, v), (w, z) in zip(got, want))
        left_lines, right_lines = [x for x in lines if x[0][0] < 650], [x for x in lines if x[0][0] >= 650]
        assert len(left_lines) == 24 and len(right_lines) == 0  # observed and chance moved to the supplement
        unmatched = set(alphabets)
        for *pts, (stroke, dash) in left_lines:
            hit = [a for a in unmatched if close_line(pts, kappa_lines[a])]
            assert len(hit) == 1 and (stroke not in colour or colour[stroke] == hit[0]), (stroke, hit)
            unmatched -= set(hit)
        # Supplementary figure: observed (solid) and chance (dashed) share for the three main alphabets, and
        # the κ bracket for HP at 20-30% identity, whose ends are the observed and chance shares of that bin.
        supp = ElementTree.parse(work / "SuppFig-same-class.svg")
        sl = [([tuple(map(float, q.split(","))) for q in e.get("points").split()], e.get("stroke"), e.get("stroke-dasharray"))
              for e in supp.getroot().iter() if e.tag.endswith("}polyline")]
        assert len(sl) == 6, len(sl)
        for pts, stroke, dash in sl:
            key = "chance_agreement" if dash not in (None, "none") else "observed_agreement"
            want = [(70 + p * 4.9, 380 - float(by_bin[colour[stroke], b][key]) * 270) for p, b in zip(ident, bins)]
            assert close_line(pts, want), (colour[stroke], key)
        bracket = [e for e in supp.find(".//*[@id='kappa-bracket']") if e.tag.endswith("}line")]
        upright = [e for e in bracket if e.get("x1") == e.get("x2")]
        assert len(bracket) == 3 and len(upright) == 1
        hp_bin = by_bin["hp_lehninger2", "(0.2, 0.3]"]
        obs_, chance_ = float(hp_bin["observed_agreement"]), float(hp_bin["chance_agreement"])
        assert abs(float(upright[0].get("y1")) - (380 - obs_ * 270)) < 0.006
        assert abs(float(upright[0].get("y2")) - (380 - chance_ * 270)) < 0.006
        assert abs((obs_ - chance_) / (1 - chance_) - float(hp_bin["kappa"])) < 0.002
        supp_ill = (work / "SuppFig-same-class-illustrator.svg").read_text(encoding="utf-8")
        supp_lines = [x.split() for x in (ROOT / "SuppFig-same-class-exports.txt").read_text(encoding="utf-8").splitlines()]
        assert [x[1] for x in supp_lines] == ["SuppFig-same-class-illustrator.svg", "SuppFig-same-class.pdf", "SuppFig-same-class-preview.png"]
        assert supp_lines[0][0] == hashlib.sha256(supp_ill.encode("utf-8")).hexdigest(), "re-export: python figure.py"
        for digest, name in supp_lines[1:]:
            assert sha(name) == digest, f"{name} is not the file exported with this SVG: python figure.py"
        assert get["cys2", "(0.2, 0.3]"]["n_kappa_defined"] == by_bin["cys2", "(0.2, 0.3]"]["n_kappa_defined"]
        assert get["hp_lehninger2", "CED-9 vs BCL2"]["kappa"].startswith("0.5141")
        # HP agrees more than amino acids in every identity bin (the panel b title).
        assert all(float(by_bin["hp_lehninger2", b]["kappa"]) > float(by_bin["protein20", b]["kappa"]) for b in bins)
        # Every HP alphabet's interval lies above protein20's in every bin, pairs or whole families resampled.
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

        s24 = {r["alphabet"]: r for r in rows(ROOT / "suppfig1_24_values.csv", ",")}
        assert set(s24) == set(alphabets)
        def side(a, aa):  # "H" in the class with leucine, "P" in the class with lysine, else None
            group = [g for g in s24[a]["classes"].split() if aa in g][0]
            return "H" if "L" in group else "P" if "K" in group else None
        agreed = [aa for aa in "ACDEFGHIKLMNPQRSTVWY" if len({side(a, aa) for a in hps}) == 1 and side(hps[0], aa)]
        assert "".join(agreed) == "ADEFHIKLMNQRSTV", agreed  # AFILMV hydrophobic, DEHKNQRST polar
        # Supplementary Fig. S1g-i values, which the Results text cites.
        ghi = {(r["panel"], r["alphabet_or_method"], r["source_or_cutoff"]): r["value"] for r in rows(ROOT / "suppfig1_ghi_values.csv", ",")}
        bits = {a: float(ghi["g", a, "Swiss-Prot 2026_03"]) for a in ("protein20", "dayhoff6", "hp_lehninger2", "cys2")}
        target = 7 * bits["protein20"]
        first_k = {a: math.ceil(target / bits[a] - 1e-9) for a in bits}  # the first whole k that reaches 7 protein20 letters
        for a, k in first_k.items():
            assert int(ghi["h", a, "first k reaching 29.18 bits"]) == k, (a, k)
        # Figure 1c and its Results paragraph use UniRef50 bits per letter (Olga, 2026-12-21).
        wide = {r["kmerseek_moltype"]: r for r in rows(ROOT / "bits_per_letter_wide.tsv")}
        u50 = {a: float(wide[a]["UniRef50 (2026_04)"]) for a in ("protein20", "dayhoff6", "hp_lehninger2", "cys2")}
        target_u50 = 7 * u50["protein20"]
        first_u50 = {a: math.ceil(round(target_u50 / u50[a], 9)) for a in u50}
        # Panel c's open square: HP at panel a's k = 17, drawn at its value and labelled with it.
        bits_17 = 17 * u50["hp_lehninger2"]
        squares = [e for e in xml.iter("{http://www.w3.org/2000/svg}rect") if (e.get("fill"), e.get("stroke")) == ("white", "#CC79A7")]
        assert len(squares) == 2, len(squares)  # the key's and the plot's
        centre = [float(squares[1].get(p)) + float(squares[1].get(w)) / 2 for p, w in (("x", "width"), ("y", "height"))]
        assert abs(centre[0] - (70 + 15 * 17)) < 0.01 and abs(centre[1] - (560 - bits_17 / 40 * 316)) < 0.01, centre
        labels_c = [e.text for e in xml.iter("{http://www.w3.org/2000/svg}text") if e.get("fill") == "#CC79A7"]
        assert labels_c.count(f"{bits_17:.2f} bits") == 1 and bits_17 < target_u50, labels_c
        # The Results paragraph says Swiss-Prot and human frequencies give the same three lengths, and quotes cys2's.
        first_db = {c: {a: math.ceil(round(7 * float(wide["protein20"][c]) / float(wide[a][c]), 9)) for a in u50}
                    for c in ("Swiss-Prot (2026_03)", "Human (2026_03)")}
        for c, got_k in first_db.items():
            assert {a: got_k[a] for a in ("protein20", "dayhoff6", "hp_lehninger2")} == {"protein20": 7, "dayhoff6": 13, "hp_lehninger2": 30}, (c, got_k)
            assert all(got_k[a] == first_u50[a] for a in ("protein20", "dayhoff6", "hp_lehninger2")), (c, got_k)
        assert first_db["Swiss-Prot (2026_03)"] == first_k, first_db  # the same lengths as Supplementary Fig. S1h
        p_cys = 0.0  # the cysteine share whose Shannon entropy is cys2's bits per letter
        lo, hi = 1e-6, 0.5
        for _ in range(60):
            p_cys = (lo + hi) / 2
            h = -(p_cys * math.log2(p_cys) + (1 - p_cys) * math.log2(1 - p_cys))
            lo, hi = (p_cys, hi) if h < bits["cys2"] else (lo, p_cys)
        medians = {(r["panel"], r["alphabet_or_method"], r["source_or_cutoff"]): float(r["value"])
                   for r in rows(ROOT / "suppfig1_ghi_values.csv", ",") if r["panel"] == "i" and r["unit"].startswith("median")}
        med = {k: medians["i", k, "1"] for k in ("run", "step", "ka")}
        gbmr = {a: float(ghi["i_setting", "step", s]) for a, s in (("gbmr7", "gbmr7.k11.c_min_x1.1"), ("gbmr4", "gbmr4.k13.c_max"))}
        gbmr_run = {a: float(ghi["i_setting", "run", s]) for a, s in (("gbmr7", "gbmr7.k11.c_min_x1.1"), ("gbmr4", "gbmr4.k13.c_max"))}
        closer = int(ghi["i_setting", "step", "closer to 1 than run"])
        step_flat = [v for (p, m, c), v in medians.items() if m == "step" and float(c) >= 0.01]
        above_one = {s for (p, m, s), v in ghi.items() if p == "i_setting" and m == "step" and s != "closer to 1 than run" and float(v) > 1}
        assert above_one == {"gbmr7.k11.c_min_x1.1", "gbmr4.k13.c_max"}
        assert 1.55 <= 1 / max(step_flat) and 1 / min(step_flat) < 1.66  # "about 1.6 times"

        kept = [r for r in trace if r["kept"] == "True"]
        n_match = sum(r["CED9_HP"] == r["BCL2_HP"] for r in kept)
        n_mismatch = len(kept) - n_match
        pid = float(p20["seqid_ali"]) * 100
        collision = {a: float(s24[a]["bits_swissprot"]) for a in ("hp_lehninger2", "cys2")}
        assert 9 <= bits["hp_lehninger2"] / bits["cys2"] < 10  # "nearly tenfold"
        # gbmr4 is the highest of the 14 grey lines (cys2 is one of them) and above Lehninger HP in every bin.
        rest = [a for a in alphabets if a not in hps and a not in ("protein20", "dayhoff6")]
        assert len(rest) == 14 and all(float(by_bin["gbmr4", b]["kappa"]) == max(float(by_bin[a, b]["kappa"]) for a in rest) for b in bins)
        assert all(float(by_bin["gbmr4", b]["kappa"]) > float(by_bin["hp_lehninger2", b]["kappa"]) for b in bins)
        # The numbers the legend, Results and README quote, against the tables, each as often as the text uses it.
        quoted = {
            "caption.md": {
                "CED-9 163–181 and BCL2 139–157": 1, "CED-9 163–188 and BCL2 139–164": 1, "CED-9 160–179 and BCL2 136–155": 1,
                "24 share their HP class": 1, "five share their amino acid": 1, "the extension adds seven more": 1,
                f"{int(by_bin['protein20', 'all']['n_pairs']):,} pairs": 1,
                f"{int(by_bin['cys2', 'all']['n_kappa_defined']):,} pairs": 1, f"{int(by_bin['cys2', 'all']['n_kappa_zero']):,}": 1,
                f"{float(p20['seqid_ali']) * 100:.1f}% identity": 1, f"{n_cols} aligned positions": 1,
                f"at most {ceil3(width_pairs)} wide": 1, f"at most {ceil3(width_family)} wide": 1,
                f"level at {len(seed)} across the seed": 1, f"kept {len(kept)}-residue region": 1, "each mismatch subtracts two": 1,
                f"the last {179 - seed[0] + 1} residues of each BH1 motif and the {WORDS[seed[-1] - 179]} after it": 1,
                ", ".join(sorted(LEHNINGER_H))[:-3] + " and Y are hydrophobic": 1,
                ", ".join(sorted(LEHNINGER_P))[:-3] + " and T are polar": 1,
                "whose κ is above Lehninger HP's in all ten bins": 1,
                f"carries {bits_17:.2f} bits, short of the {target_u50:.2f} bits": 1,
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
                f"only {p_cys * 100:.2f}% of Swiss-Prot residues": 1, f"{target:.2f} bits": 1, f"{target_u50:.2f} bits": 1,  # the note on S1h (Swiss-Prot); the Results paragraph (UniRef50)
                f"{first_u50['dayhoff6']} residues for dayhoff6": 1,
                f"{first_u50['hp_lehninger2']} for Lehninger HP;": 1, f"needs {first_u50['cys2']}": 1,
                f"(7, {first_u50['dayhoff6']} and {first_u50['hp_lehninger2']}) are the same with Swiss-Prot or human frequencies": 1,
                f"cys2 needs {first_db['Swiss-Prot (2026_03)']['cys2']} with Swiss-Prot and {first_db['Human (2026_03)']['cys2']} with human frequencies": 1,
                f"A {first_k['hp_lehninger2']}-residue hydrophobic–polar k-mer": 2,
                f"HP carries {(first_u50['hp_lehninger2'] - 1) * u50['hp_lehninger2']:.2f} bits": 1,
                f"a median of {med['run']:.2f}, {med['step']:.2f} and {med['ka']:.2f} chance matches": 1,
                f"closer to one in {closer} of the 22 settings": 1, f"gbmr7 (k = 11) from {gbmr_run['gbmr7']:.2f} to {gbmr['gbmr7']:.2f}": 1,
                f"gbmr4 (k = 13) from {gbmr_run['gbmr4']:.2f} to {gbmr['gbmr4']:.2f}": 1,
                f"between {min(step_flat):.2f} and {max(step_flat):.2f} of the expected": 1,
                f"{len(agreed)} of the 20": 2, f"{WORDS[n_mismatch]} HP mismatches": 1, f"{n_match} positions share": 1,
                f"ends {WORDS[kept_ends[1] - 179]} residues beyond": 1, f"at {pid:.1f}% identity": 1,
                f"at {first_u50['hp_lehninger2'] - 1} residues": 1, "nearly tenfold": 2,
                f"HP {collision['hp_lehninger2']:.3f} and cys2 {collision['cys2']:.3f} chance-match bits per letter": 1,
                f"k* for cys2, {int(s24['cys2']['kstar'])} residues": 1,
            },
            "README.md": {
                "163–181": 1, "X-drop stops at 155 and 194": 1, "CED-9 163–188 and BCL2 139–164": 1, "S = 20": 1,
                f"sha256 {sha('sf1_pfam_class_agreement_by_identity.csv')[:8]}… and {sha('sf1_ced9_bcl2_pfam_pair.csv')[:8]}…": 1,
                f"sha256 {sha('suppfig1_ghi_values.csv')[:8]}…": 1,
                "CED-9 " + ", ".join(str(seed[0] + j) for j in range(len(seed) - 17)) + f" and {seed[-1] - 16}": 1,
                f"−{2} per mismatch, and stops once the score is more than 8 below its best": 1,
            },
        }
        for name, phrases in quoted.items():
            text = (ROOT / name).read_text(encoding="utf-8")
            for phrase, expected_times in phrases.items():
                found = times(phrase, text)
                assert found == expected_times, f"{name} says {phrase!r} {found} times, expected {expected_times}"
    # The text under "## Results", up to the next "##" heading.
    print_citation_order(re.split(r"(?m)^## ", (ROOT / "results.md").read_text(encoding="utf-8").split("## Results\n", 1)[1])[0])
    print("Verified Figure 1 v15: SVGs and tables rebuild identically; exports, HP classes and quoted numbers checked.")


if __name__ == "__main__":
    main()
