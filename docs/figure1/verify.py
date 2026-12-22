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
from itertools import zip_longest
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
WORDS = {1: "one", 2: "two", 3: "three", 5: "five", 7: "seven", 9: "nine"}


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
    """First citation of each lettered panel: {(figure, letter): (position, 40 characters around it, figure as written)},
    and the letters that only a range covers.

    A range such as Fig. 1a–c counts as its first letter. A figure without a letter and a "[no current panel; ...]"
    placeholder are skipped. "Fig. S1a" and "Supplementary Fig. 1a" are the same panel. A letter without a number counts
    if punctuation or "and" follows it, or if it is the next letter: "Fig. 1a, b" and "Fig. 1a and b show", but not
    "Fig. 1b, a grouping" or "Fig. 1c, k = 17".
    """
    text = re.sub(r"(?i)\[no current panel;(?:[^\[\]]|\[[^\[\]]*\])*\]", lambda m: " " * len(m[0]), text)
    figure = re.compile(r"(?:\b(suppl?(?:ement\w*)?\.?|extended\s+data)\s+)?\bfig(?:ure)?s?\.?\s*(?=S?\d+[a-z](?![a-z]))", re.I)
    # One panel and what joins it to the one before: 1a, S1a, 1a–c, 1a–1c, or a bare b. Not "k = 17", "k-mers" or "3D".
    panel = re.compile(r"(?:(?:\s*[,;&]\s*(?:and\s+)?|\s+and\s+)(?![23]D\b))?(?:([Ss]?)(\d+)([A-Za-z])|([a-z]))(?:[–-](?:[Ss]?\d+)?([a-z]))?(?![A-Za-z0-9]|-[A-Za-z]|\s*[=<>≤≥≈])")
    ends = re.compile(r"\s*(?:[,;.:)\]&]|and\b|\Z)")
    first, ranged = {}, set()
    for m in figure.finditer(text):
        end, last = m.end(), ""
        while True:
            p = panel.match(text, end)
            if not p or p[4] and not ends.match(text, p.end()) and ord(p[4]) != ord(last) + 1:
                break
            if p[2]:
                s, number = p[1].upper(), p[2]
                kind = "Extended Data " if m[1] and m[1][0] in "Ee" else "Supplementary " if m[1] or s else ""
            fig, letter, at, end = f"{kind}Fig. {number}", (p[3] or p[4]).lower(), p.start(1 if p[2] else 4), p.end()
            last = p[5] or letter
            around = re.sub(r"\s", " ", text[max(0, at - 20):max(0, at - 20) + 40])
            first.setdefault((fig, letter), (at, around, f"{kind}Fig. {s}{number}"))
            ranged |= {(fig, chr(o)) for o in range(ord(letter) + 1, ord(last) + 1)}
    return first, ranged - set(first)


def print_citation_order(text):
    """Print where the Results first cite each panel, and an ORDER: line for each one cited too early.

    Olga's rule: panels are first cited in order. A person decides how to repair the order, so this never fails.
    """
    first, ranged = citations(text)
    if not first:
        print('ORDER: not checked, because no lettered panel is cited under "## Results" in results.md')
        return
    print("First citation of each panel in results.md, by position in the Results text:")
    for (_, letter), (position, around, name) in sorted(first.items(), key=lambda x: (x[1][0], x[0])):
        print(f"  {name + letter:<24}{position:>6}  {around}")
    for fig, letter in sorted(first, key=lambda p: (p[0].split("Fig.")[0], int(p[0].split()[-1]), p[1])):
        at, _, name = first[fig, letter]
        before = [chr(o) for o in range(ord("a"), ord(letter))]
        later = [e for e in before if (fig, e) in first and first[fig, e][0] > at]
        in_range = [e for e in before if (fig, e) in ranged]
        never = [e for e in before if (fig, e) not in first and e not in in_range]
        if never or in_range or later:
            why = [f"{name}{', '.join(panels)} {verb[len(panels) > 1]}" for panels, verb in (
                (never, ("is never cited", "are never cited")), (in_range, ("is cited only inside a range", "are cited only inside a range")),
                (later, ("comes later", "come later"))) if panels]
            print(f"ORDER: {name}{letter} is cited before {name}{min(never + in_range + later)} ({'; '.join(why)})")


def main():
    if hasattr(sys.stdout, "reconfigure"):  # not in Jupyter
        sys.stdout.reconfigure(errors="backslashreplace")  # the citation table prints manuscript text, such as κ, to any terminal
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
        # Since 2026-12-21: Figure 1 is kmerseek's steps (a), Δκ against identity (b) and bits per k-mer (c);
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
        texts = [(float(e.get("x")) + dx, float(e.get("y")) + dy - yc, "".join(e.itertext())) for e, dx, dy in items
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
        assert len(values) == 24 * 10 + 3  # every alphabet in panel b, plus CED-9 vs BCL2 for three of them
        get = {(r["alphabet"], r["identity_bin"]): r for r in values}
        for column_name in ["kappa", "observed_agreement", "chance_agreement", "mean_identity", "n_pairs", "n_kappa_defined", "n_kappa_zero"]:
            assert all(get[a, b][column_name] == by_bin[a, b][column_name] for a in alphabets for b in bins), column_name
        # Figure 1b read back: every 10-point line is one alphabet's Δκ, its mean κ minus protein20's in the same bin.
        ident = [float(by_bin["protein20", b]["mean_identity"]) * 100 for b in bins]
        colour = {"#152d40": "protein20", "#CC79A7": "hp_lehninger2", "#009E73": "dayhoff6"}  # cys2 is a grey line
        lines = [[tuple(map(float, q.split(","))) for q in e.get("points").split()] + [(e.get("stroke"), e.get("stroke-dasharray"))]
                 for e, dx, dy in placed(xml.getroot()) if e.tag.endswith("}polyline") and len(e.get("points").split()) == 10]
        gain = {(a, b): float(by_bin[a, b]["kappa"]) - float(by_bin["protein20", b]["kappa"]) for a in alphabets for b in bins}
        assert all(get[a, b]["kappa_minus_protein20"] == f"{gain[a, b]:.6f}" for a in alphabets for b in bins)
        y_b = lambda v: 424 - (v + 0.02) / 0.42 * 206
        gain_lines = {a: [(70 + p * 4.6, y_b(gain[a, b])) for p, b in zip(ident, bins)] for a in alphabets}
        close_line = lambda got, want: all(abs(u - w) < 0.006 and abs(v - z) < 0.006 for (u, v), (w, z) in zip(got, want))
        left_lines, right_lines = [x for x in lines if x[0][0] < 650], [x for x in lines if x[0][0] >= 650]
        assert len(left_lines) == 17 and len(right_lines) == 0  # observed and chance moved to the supplement
        unmatched = {a for a in alphabets if a == "hp_lehninger2" or not a.startswith("hp_")}  # the other HP alphabets are the band
        for *pts, (stroke, dash) in left_lines:
            hit = [a for a in unmatched if close_line(pts, gain_lines[a])]
            assert len(hit) == 1 and colour.get(stroke, "grey") == (hit[0] if hit[0] in colour.values() else "grey"), (stroke, hit)
            unmatched -= set(hit)
        assert not unmatched, unmatched
        panel_b = xml.find(".//*[@id='panel-b']")
        polygons = [([tuple(map(float, q.split(","))) for q in e.get("points").split()], e.get("fill")) for e in panel_b.iter() if e.tag.endswith("}polygon")]
        # The pale band runs along the highest of the eight HP alphabets and back along the lowest.
        hp_gain = [[gain[a, b] for a in alphabets if a.startswith("hp_")] for b in bins]
        edge = [(70 + p * 4.6, y_b(max(g))) for p, g in zip(ident, hp_gain)] + [(70 + p * 4.6, y_b(min(g))) for p, g in zip(ident, hp_gain)][::-1]
        wide = [q for q in polygons if len(q[0]) == 20]
        assert len(wide) == 1 and wide[0][1] == "#F4DCE9" and close_line(wide[0][0], edge), "Figure 1b's band is not the range of the HP alphabets"
        # The stars: CED-9 vs BCL2, each alphabet's κ minus protein20's. A star's first point is 9 above its centre;
        # the key's stars are smaller and sit above the plot.
        one = {r["alphabet"]: r for r in rows(ROOT / "sf1_ced9_bcl2_pfam_pair.csv", ",")}
        star_gain = {a: float(one[a]["kappa"]) - float(one["protein20"]["kappa"]) for a in ("dayhoff6", "hp_lehninger2", "protein20")}
        drawn_stars = [(colour[c], q[0]) for q, c in polygons if len(q) == 10 and q[0][1] > 200]
        assert [a for a, _ in drawn_stars] == ["dayhoff6", "hp_lehninger2", "protein20"], drawn_stars
        for a, (x, y) in drawn_stars:
            assert abs(x - (70 + float(one[a]["seqid_ali"]) * 460)) < 0.006 and abs(y + 9 - y_b(star_gain[a])) < 0.006, (a, x, y)
        # The y axis numbers sit on their own values.
        ticks = {e.text: float(e.get("y")) for e in panel_b.iter("{http://www.w3.org/2000/svg}text") if re.fullmatch(r"0\.\d", e.text or "")}
        assert ticks.keys() == {"0.0", "0.1", "0.2", "0.3", "0.4"} and all(abs(y - 5 - y_b(float(v))) < 0.006 for v, y in ticks.items()), ticks
        # The worked example under the plot: κ from the observed and chance agreement of one bin, and its Δκ bracket.
        ex, ex20 = by_bin["hp_lehninger2", "(0.2, 0.3]"], by_bin["protein20", "(0.2, 0.3]"]
        o, c = 100 * float(ex["observed_agreement"]), 100 * float(ex["chance_agreement"])
        example = [f"Bracket: HP at >20% to 30% identity. Observed {o:.1f}%, chance {c:.1f}%,",
                   f"gap {o - c:.1f} points. κ = gap / (100 − chance) = {o - c:.1f} / {100 - c:.1f} = {(o - c) / (100 - c):.2f}",
                   f"(mean κ over the {int(ex['n_pairs']):,} pairs: {float(ex['kappa']):.3f}). Δκ = {float(ex['kappa']):.3f} − {float(ex20['kappa']):.3f} = {gain['hp_lehninger2', '(0.2, 0.3]']:.2f}"]
        texts_b = [e.text for e in panel_b.iter("{http://www.w3.org/2000/svg}text")]
        assert [x for x in texts_b if x in example] == example, example
        rule = panel_b.find(".//*[@id='gain-bracket']")
        upright = [e for e in rule if e.tag.endswith("}line") and e.get("x1") == e.get("x2")]
        assert len(rule) == 4 and len(upright) == 1 and rule[3].text == f"{gain['hp_lehninger2', '(0.2, 0.3]']:.2f}"
        ends = [float(upright[0].get(q)) for q in ("x1", "y1", "y2")]
        assert close_line([ends[:2], (ends[0], ends[2])], [(82 + ident[2] * 4.6, y_b(gain["hp_lehninger2", "(0.2, 0.3]"])), (82 + ident[2] * 4.6, y_b(0))]), ends
        hp_line = {b: gain["hp_lehninger2", b] for b in bins}
        assert max(hp_line, key=hp_line.get) == "(0.2, 0.3]"  # the legend says where the gain is largest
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
        # Panel c: every mark, in drawing order, against the list its numbers give. k is panel a's, as printed there.
        k_a = int(re.search(r"shared (\d+)-mers", " ".join(labels))[1])
        bits_a = k_a * u50["hp_lehninger2"]
        assert bits_a < target_u50  # the legend says "short of"
        panel_c = xml.find(".//*[@id='panel-c']")
        holder = list(xml.getroot())[-2]  # only the figure's name is drawn after it, so nothing covers panel c
        assert (holder.attrib, list(holder), panel_c.attrib) == ({"transform": "translate(618 506)"}, [panel_c], {"id": "panel-c"}), "panel c is moved, hidden or not drawn last"
        ink, grey, pink = "#152d40", "#465d6e", "#CC79A7"
        ink_of = {"protein20": ink, "dayhoff6": "#009E73", "hp_lehninger2": pink}
        num = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
        words_at = lambda x, y, words, colour=ink, anchor="start", weight="400", size="15": ("text", num(x), num(y), size, weight, colour, anchor, words)
        line_at = lambda x1, y1, x2, y2, colour, width="2.4", dash="none": ("line", num(x1), num(y1), num(x2), num(y2), colour, width, dash)
        dot_at = lambda x, y, colour: ("circle", num(x), num(y), "5", colour)
        square_at = lambda x, y: ("rect", num(x), num(y), "10", "10", "white", pink, "2")
        x_c, y_c = lambda k: 70 + 15 * k, lambda b: 560 - b / 40 * 316
        want_c = [words_at(0, 36, "c", weight="700", size="18.5"),
                  words_at(22, 36, f"A {first_u50['protein20']}-letter protein20 word is equivalent to a {first_u50['hp_lehninger2']}-letter HP word", weight="700", size="16"),
                  words_at(0, 60, "Bits per k-mer = k × bits per letter (UniRef50 2026_04 frequencies,", grey), words_at(0, 80, "letters treated as independent)", grey)]
        for x, a, name in zip((0, 160, 320), ink_of, ("protein20", "dayhoff6", "HP")):
            want_c += [line_at(x, 101, x + 28, 101, ink_of[a]), words_at(x + 36, 106, name)]
        want_c += [line_at(0, 130, 28, 130, grey, "1.6", "7 5"), words_at(36, 135, f"{target_u50:.2f} bits: a 7-residue amino-acid k-mer"),
                   dot_at(14, 159, grey), words_at(36, 164, "First whole k that reaches it"),
                   square_at(9, 183), words_at(36, 193, f"k = {k_a}, the k-mer length in panel a")]
        for v in range(0, 41, 10):
            want_c += [line_at(70, y_c(v), 550, y_c(v), "#d1dce2", "1"), words_at(60, y_c(v) + 5, str(v), grey, "end")]
        want_c += [words_at(x_c(k), 582, str(k), grey, "middle") for k in range(0, 33, 8)]
        want_c += [words_at(310, 602, "k-mer length (residues)", ink, "middle"), ("g", "translate(20,402.0) rotate(-90)"), words_at(0, 0, "Mean bits per k-mer", ink, "middle"),
                   line_at(70, y_c(target_u50), 550, y_c(target_u50), grey, "1.6", "7 5")]
        for a in reversed(list(ink_of)):  # each line runs from 0 to the edge of the plot
            k = min(32, 40 / u50[a])
            want_c.append(line_at(70, 560, x_c(k), y_c(k * u50[a]), ink_of[a]))
        for a, k in first_u50.items():
            if a in ink_of:
                x, y = x_c(k), y_c(k * u50[a])
                want_c += [dot_at(x, y, ink_of[a]), words_at(x - 8, y - 12, f"k = {k}", ink_of[a], "end", "700")]
        x, y = x_c(k_a), y_c(bits_a)
        want_c += [square_at(x - 5, y - 5), words_at(x + 10, y + 16, f"{bits_a:.2f} bits", pink, weight="700")]
        got_c = [(e.tag.split("}")[1], *(v for name, v in e.attrib.items() if name != "font-family"), *([e.text] if e.tag.endswith("}text") else []))
                 for e in list(panel_c.iter())[1:]]
        for got, want in zip_longest(got_c, want_c):
            assert got == want, f"Figure 1c draws {got}, expected {want}"
        squares = [e for e in xml.iter("{http://www.w3.org/2000/svg}rect") if (e.get("fill"), e.get("stroke")) == ("white", pink)]
        assert len(squares) == 2, f"{len(squares)} open pink squares on the page, expected panel c's two"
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
                f"gain is largest, {hp_line['(0.2, 0.3]']:.3f}, at more than 20% and at most 30% identity": 1, f"falls to {hp_line[bins[-1]]:.3f} above 90%": 1,
                f"mean κ is {float(by_bin['hp_lehninger2', '(0.2, 0.3]']['kappa']):.3f} against {float(by_bin['protein20', '(0.2, 0.3]']['kappa']):.3f} for protein20": 1,
                f"for Lehninger HP ({star_gain['hp_lehninger2']:.3f}), dayhoff6 ({star_gain['dayhoff6']:.3f}) and protein20 (0, the reference)": 1,
                f"[The open square marks k = {k_a}, the k-mer length in panel a: a {k_a}-residue HP k-mer carries {bits_a:.2f} bits, short of the {target_u50:.2f} bits of the dashed line": 1,
                f"[The drawing is worked out on this one pair, not taken from a database search, from {WORDS[len(seed) - k_a + 1]} overlapping {k_a}-residue stretches (k-mers, k = {k_a}) that match in the hydrophobic–polar (HP) alphabet": 1,
                # Typed here, from kmerseek v0.6.0: README.md (300 human proteins, k = 19), scripts/evalue_columns_ced9.sbatch (cut-offs off), src/rust/main.rs (defaults).
                f"the Kmerseek 0.6.0 README reports the same kept region, CED-9 {kept[0]['CED9']}–{kept[-1]['CED9']}, from a search at k = 19 of 300 human proteins (UniProt's results for BCL2), run with Kmerseek's cut-offs off; its defaults would leave BCL2 out": 1,
                f"The dashed line is {target_u50:.2f} bits": 1, "Pink marks the Lehninger HP alphabet in all three panels": 1,
                f"Each filled point marks the first whole k that reaches it: {first_u50['protein20']} for protein20, {first_u50['dayhoff6']} for dayhoff6 and {first_u50['hp_lehninger2']} for Lehninger HP": 1,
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
        legend = (ROOT / "caption.md").read_text(encoding="utf-8").splitlines()  # lines 1, 3 and 5 are panels a, b and c
        for line, start in ((1, "[The drawing is worked out on this one pair"), (1, "Pink marks"), (5, "The dashed line is"), (5, "Each filled point marks"), (5, "[The open square marks")):
            assert start in legend[line - 1], f"caption.md line {line} no longer says {start!r}"
    # The text under "## Results", up to the next "##" heading.
    results = re.search(r"(?ms)^## Results\b[^\n]*\n(.*?)(?=^## |\Z)", (ROOT / "results.md").read_text(encoding="utf-8"))
    print_citation_order(results[1] if results else "")
    print("Verified Figure 1 v15: SVGs and tables rebuild identically; exports, HP classes and quoted numbers checked.")


if __name__ == "__main__":
    main()
