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
          "alphabets_v060.tsv", "bits_per_letter_wide.tsv", "ksizes_to_test_24_alphabets.tsv", "fig1c_pairs_with_run_by_identity.tsv")
OUTPUTS = ("Figure1-v16.svg", "Figure1-v16-illustrator.svg", "Figure1-v16-values.tsv", "extension.tsv",
           "SuppFig-alphabets.svg", "SuppFig-alphabets-illustrator.svg",
           "SuppFig-same-class.svg", "SuppFig-same-class-illustrator.svg")
# kmerseek v0.6.0, src/rust/alphabets.rs: build_hp(b"AFGILMPVWY", b"CDEHKNQRST") for hp_lehninger2.
# Written out here, not imported from figure.py, so a wrong class there cannot pass.
LEHNINGER_H, LEHNINGER_P = set("AFGILMPVWY"), set("CDEHKNQRST")
# The copied tables, by full sha256, so an edited or regenerated copy fails here and not only in the README.
SOURCES = {
    "proteins.txt": "e19518d4336f272c155a56b8d44c2591c2e5d4298d3b26403c1a8a5f78211325",  # CED9_CAEEL (P41958) and BCL2_HUMAN (P10415), the sequences of tables/sf1_ced9_bcl2.fasta
    "sf1_pfam_class_agreement_by_identity.csv": "3597ccb76eb4259c3921b803b842fd371e54a70182e5dcbd55406b8eb03d69d6",  # 106cf24d:tables/
    "sf1_ced9_bcl2_pfam_pair.csv": "4484f168f3c4bda5d20aedbded382047d9f3e0b29089a2518c7e0426945b0793",  # 106cf24d:tables/
    "suppfig1_ghi_values.csv": "7d25af08b7d13aef2645a06bb039c538756c045c8d34c9611d0462b284ae9929",  # tables/, from scripts/plot_suppfig1_ghi.py (panel i: kmerseek 0.6.0)
    "suppfig1_24_values.csv": "6ff5ceeda384159d42e0694e3060a5f4268a796121c4d5f09c324e0647a95261",  # cadcbf6e:tables/
    "alphabets_v060.tsv": "f51714f69f647f53525c24802dae6b7f9cec3c8b0478e652666c47aec1c82674",  # ee533262:docs/figure1b/ (PR 257)
    "bits_per_letter_wide.tsv": "f70d1231fe452dfdcba4042a4888150145efc32a2f2a7cc0fd1781683fdeff51",  # ee533262:docs/figure1b/ (PR 257)
    "ksizes_to_test_24_alphabets.tsv": "a8235f76f20b128956c8ac4a11b16f21038c7ec30916b6d89192fd3c42be1fbe",  # cd0c99a3:tables/
    "fig1c_pairs_with_run_by_identity.tsv": "d18ae5d4ef7ecabf007e332e04ce411b5363bc32be1c8443feba9d4ae4fd6797",  # tables/, from scripts/sf1_pfam_class_agreement.py runs
}
# How the pairs of panels b and c were chosen. No table here holds it, so it is typed, from the run that made the tables: Sherlock job
# 56446214 (scripts/sf1_pfam_class_agreement.py, docstring and MIN_COLS; pairs from scripts/pfam_seed_pair_alignments.py --per-family 6).
PER_FAMILY, MIN_POSITIONS = 6, 50
PDF_FONTS = {b"ArialMT", b"Arial-BoldMT", b"CourierNewPSMT", b"CourierNewPS-BoldMT", b"CourierNewPS-ItalicMT", b"Arial-ItalicMT"}
SANS = "Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "Liberation Mono, Courier New, monospace"
GOLD, MID_TEAL = "#BFA065", "#2D7A8F"  # panel a's hydrophobic and polar squares
ICONS = ("1625c734760c", "f2bf062d738b")  # start of the sha256 of the search and database outlines
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def rows(path, delimiter="\t"):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def hp(aa):
    assert aa in LEHNINGER_H | LEHNINGER_P, aa
    return "H" if aa in LEHNINGER_H else "P"


def sha(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


def times(phrase, text):
    """How often phrase occurs as a whole: no digit, point or comma just before it, no digit just after, also not behind a point or comma."""
    return len(re.findall(r"(?<![\d.,])" + re.escape(phrase) + r"(?![.,]?\d)", text))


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


def num(v):
    """A coordinate as figure.py writes it: two decimals, no trailing zeros."""
    return f"{v + 0.0:.2f}".rstrip("0").rstrip(".")


def mark(tag, text=None, **names):
    """One expected element: its tag, its attributes by name (stroke_width stands for stroke-width), its words if it is a text, and
    how many elements sit directly inside it (none, except in a group: see in_group)."""
    return tag, {name.replace("_", "-"): value for name, value in names.items()}, text, 0


def in_group(marks, **names):
    """A group and everything inside it, in drawing order."""
    direct, skip = 0, 0
    for *_, children in marks:  # a mark inside an inner group is not counted
        if skip:
            skip += children - 1
        else:
            direct, skip = direct + 1, children
    return [(*mark("g", **names)[:3], direct), *marks]


def drawn_marks(panel):
    """Every element inside panel, in drawing order, as mark() and in_group() write them."""
    return [(e.tag.split("}")[1], {k: hashlib.sha256(x.encode()).hexdigest()[:12] if k == "d" else x for k, x in e.attrib.items()}, e.text if e.tag.endswith("}text") else None, len(e)) for e in list(panel.iter())[1:]]


def k_min(alphabet):
    """The smallest k to test for an alphabet."""
    return next(int(r["k_min"]) for r in rows(ROOT / "ksizes_to_test_24_alphabets.tsv") if r["alphabet"] == alphabet)


def shared_kmers(proteins, k):
    """The 1-based starts, in both proteins, of every HP k-mer they share, counted over both whole sequences."""
    first, second = ("".join(map(hp, p)) for p in proteins)
    return [(i + 1, j + 1) for i in range(len(first) - k + 1) for j in range(len(second) - k + 1) if first[i:i + k] == second[j:j + k]]


def panel_a_marks(trace, proteins):
    """Every mark of panel a, in drawing order, from the extension table (checked in main) and the two sequences."""
    ink, grey, faint, rose, yellow, olive, pale = "#152d40", "#465d6e", "#758796", "#C4A5B5", "#F0E442", "#b8ab00", "#d1dce2"

    def words(x, y, text, colour=ink, bold=False, anchor="start", size="16", font=SANS, italic=False):
        style = {"font_style": "italic"} if italic else {}
        return mark("text", str(text), x=num(x), y=num(y), font_family=font, font_size=size, font_weight="700" if bold else "400", fill=colour, text_anchor=anchor, **style)

    def line(x1, y1, x2, y2, colour, width, dash="none"):
        return mark("line", x1=num(x1), y1=num(y1), x2=num(x2), y2=num(y2), stroke=colour, stroke_width=width, stroke_dasharray=dash)

    def box(x, y, w, h, fill, stroke, width="1.6"):
        return mark("rect", x=num(x), y=num(y), width=num(w), height=num(h), fill=fill, stroke=stroke, stroke_width=width)

    def tiles(x, y, letters, w):
        out = []
        for j, c in enumerate(letters):
            out += [mark("rect", x=num(x + j * w), y=num(y - 19), width=num(w - 1), height="25", fill=GOLD if c == "H" else MID_TEAL),
                    words(x + j * w + w / 2 - 0.5, y, c, ink if c == "H" else "white", True, "middle", font=MONO)]
        return out

    ring = lambda x, y: mark("circle", cx=num(x), cy=num(y), r="5.8", fill="white", stroke=rose, stroke_width="2.4")
    column = lambda i: 398 + 12.5 * (i - 155)
    height = lambda score: 261 - (score - 8) * 10
    at = {int(r["CED9"]): r for r in trace}
    seed = [i for i in at if at[i]["seed"] == "True"]
    kept = [i for i in at if at[i]["kept"] == "True"]
    n_same = sum(at[i]["CED9_HP"] == at[i]["BCL2_HP"] for i in kept)
    n_aa = sum(at[i]["CED9_AA"] == at[i]["BCL2_AA"] for i in kept)
    n_diff, n_seed, n_kept = len(kept) - n_same, len(seed), len(kept)
    # Titles and the keys.
    keys = [words(18, 36, "a", bold=True, size="18.5"), words(40, 36, "Kmerseek extends an exact match in a biochemical alphabet", bold=True)]
    for x, step, name in ((18, 1, "Convert to HP classes"), (304, 2, "Extend the exact match in both directions"), (924, 3, "Map overlapping features")):
        keys += [words(x, 80, step, bold=True), words(x + 16, 80, name, bold=True)]
    keys += tiles(18, 112, "H", 23) + [words(47, 112, "Hydrophobic")] + tiles(150, 112, "P", 23) + [words(179, 112, "Polar")]
    keys += [words(18, 140, "Lehninger HP alphabet", grey), words(18, 160, "H " + "".join(sorted(LEHNINGER_H)) + "  P " + "".join(sorted(LEHNINGER_P)), grey, size="13", font=MONO),
             line(310, 101, 310, 112, ink, "2"), words(320, 112, "Class match +1"), words(448, 113, "×", bold=True, anchor="middle"), words(460, 112, "Mismatch −2"),
             line(574, 98, 574, 116, ink, "2", "2 3"), words(584, 112, "X-drop stop: more than 8 below best"),
             line(310, 132, 310, 142, rose, "1.2"), ring(310, 132), words(322, 138, "Best endpoint"),
             box(452, 128, 14, 11, yellow, olive), words(474, 138, f"Exact seed ({n_seed} aa)"), box(626, 128, 14, 11, "white", olive), words(648, 138, f"Extension (+{n_kept - n_seed} aa)"),
             words(800, 138, "A", bold=True, anchor="middle", font=MONO), words(812, 138, "Kept"),
             words(800, 162, "A", faint, anchor="middle", font=MONO, italic=True), words(812, 162, "Not kept", faint, italic=True),
             box(924, 101, 14, 11, "none", ink), words(946, 112, "BH1 motif (20 aa)"),
             mark("polygon", points="930,128 944,128 938,139 924,139", fill=grey, fill_opacity="0.15"), words(952, 138, "Kept region in both proteins")]
    # Step 1. The outlines of the two icons are compared by hash.
    steps = []
    for i, (name, seq, role, outline) in enumerate((("CED-9", proteins[0], "Query", ICONS[0]), ("BCL2", proteins[1], "Target, in a database", ICONS[1]))):
        y = 130 + 106 * i
        steps += [words(18, y, name, bold=True), words(224, y + 29, "…"),
                  mark("path", transform=f"translate(88 {y - 16}) scale({20 / 960}) translate(0 960)", d=outline, fill=ink), words(113, y, role, grey)]
        steps += [words(27.5 + 20 * j, y + 29, aa, anchor="middle", font=MONO) for j, aa in enumerate(seq[:10])]
        steps += in_group(tiles(18, y + 60, "".join(map(hp, seq[:10])), 20), id=f"step1-{name.lower()}") + [words(224, y + 60, "…")]
    # Step 2: the score line above the four rows.
    first, last, middle = min(at), max(at), column((seed[0] + seed[-1]) / 2)
    steps += [words(304, 116, "Score", bold=True),
              mark("rect", x=num(column(seed[0] - 0.5)), y="130", width=num(n_seed * 12.5), height="143", fill=yellow, fill_opacity="0.45")]
    for score in (8, 12, 16, 20):
        steps += [line(column(first) - 7, height(score), column(last) + 7, height(score), pale, "1"), words(378, height(score) + 5, score, grey, anchor="end", size="15")]
    steps += [words(middle, 196, "Exact seed", bold=True, anchor="middle"), words(middle, 214, f"{len(shared_kmers(proteins, k_min('hp_lehninger2')))} shared {k_min('hp_lehninger2')}-mer", anchor="middle")]
    for way, end in ((-1, column(seed[0])), (1, column(seed[-1]))):  # the two arrows
        tip = end + way * 65
        steps += [line(end, 111, tip, 111, ink, "2"), line(tip, 111, tip - way * 8, 106, ink, "2"), line(tip, 111, tip - way * 8, 116, ink, "2")]
    steps += [words(middle, 116, f"{n_seed} HP matches", bold=True, anchor="middle")]
    steps += [line(column(i), 130, column(i), 275, ink, "2", "2 3") for i in (first, last)]
    steps += [mark("polyline", points=" ".join(f"{num(column(i))},{num(height(int(at[i]['score'])))}" for i in sorted(at)), fill="none", stroke=rose, stroke_width="3", stroke_linejoin="round", stroke_dasharray="none")]
    for i in (kept[0], kept[-1]):
        y = height(int(at[i]["score"]))
        steps += [line(column(i), y, column(i), 276, rose, "1.2"), ring(column(i), y), words(column(i), y - 12, at[i]["score"], bold=True, anchor="middle")]
    bh1 = [at[i] for i in range(160, 180)]
    aa, cl = (sum(r["CED9_" + what] == r["BCL2_" + what] for r in bh1) / len(bh1) for what in ("AA", "HP"))
    steps += in_group([box(column(159.5), y, 250, 20, "none", ink) for y in (297, 397)]
                      + [words(column(159.5) + 125, 435, f"BH1 motif (20 aa): {aa:.0%} same amino acid, {cl:.0%} same HP class", bold=True, anchor="middle")], id="bh1-alignment")
    for i in sorted(at):
        x, r, keep = column(i), at[i], i in kept
        shade = ink if keep else faint
        for who, y_aa, y_hp in (("CED9", 313, 342), ("BCL2", 413, 384)):
            steps += [words(x, y_aa, r[who + "_AA"], shade, keep, "middle", font=MONO, italic=not keep)]
            steps += tiles(x - 5.75, y_hp, r[who + "_HP"], 12.5) if keep else [words(x, y_hp, r[who + "_HP"], faint, anchor="middle", font=MONO, italic=True)]
        steps += [line(x, 352, x, 361, shade, "2") if r["CED9_HP"] == r["BCL2_HP"] else words(x, 362, "×", shade, True, "middle")]
    steps += [words(294, y, name, bold=True) for y, name in ((313, "CED-9"), (342, "CED-9 HP"), (384, "BCL2 HP"), (413, "BCL2"))]
    steps += [box(column(kept[0] - 0.5), 278, n_kept * 12.5, 7, "white", olive), mark("rect", x=num(column(seed[0] - 0.5)), y="278", width=num(n_seed * 12.5), height="7", fill=yellow), words(294, 286, "Kept", bold=True)]
    # Step 3: 0.78 units per residue from x 928.
    along = lambda position: 928 + (position - 1) * 0.78
    a, b, wide = along(kept[0]), along(kept[0] - 24), n_kept * 0.78
    steps += [mark("polygon", points=f"{num(a)},182 {num(a + wide)},182 {num(b + wide)},229 {num(b)},229", fill=grey, fill_opacity="0.15", stroke="none")]
    for name, length, start, x, y, motif, bar, label in (("CED-9", len(proteins[0]), kept[0], a, 162, 160, 172, 130), ("BCL2", len(proteins[1]), kept[0] - 24, b, 249, 136, 229, 293)):
        steps += [line(928, y, 928 + length * 0.78, y, grey, "4"), box(along(motif), y - 7, 15.6, 14, "none", ink), box(x, bar, wide, 10, "white", olive),
                  box(x + (seed[0] - kept[0]) * 0.78, bar, n_seed * 0.78, 10, yellow, olive), words(928, label, name, bold=True), words(992, label, f"BH1 {motif}–{motif + 19}", bold=True),
                  words(928 + length * 0.78 + 6, y + 6, length, grey), words(x + wide + 6, bar + 10, f"{start}–{start + n_kept - 1}", bold=True)]
    steps += [words(1050, y, text, bold=True, anchor="middle") for y, text in ((350, f"{n_same} of {n_kept} HP matches"), (380, f"{n_aa} of {n_kept} same amino acid"), (410, f"S = {n_same} − 2 × {n_diff} = {n_same - 2 * n_diff}"))]
    return in_group(keys + in_group(steps, transform="translate(0 56)"), id="panel-a")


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


def print_citation_order(text, drawn="abc"):
    """Print where the Results first cite each panel, and an ORDER: line for each one cited too early and for
    each panel that Figure 1 draws and the Results never cite.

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
    for letter in drawn:
        if ("Fig. 1", letter) not in first and ("Fig. 1", letter) not in ranged:
            print(f"ORDER: Fig. 1{letter} is drawn, but the Results never cite it")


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
        svg = (work / "Figure1-v16.svg").read_text(encoding="utf-8")
        illustrator = (work / "Figure1-v16-illustrator.svg").read_text(encoding="utf-8")
        # The Illustrator copy is the main SVG with only the two font lists renamed.
        assert set(re.findall(r'font-family="([^"]*)"', svg)) == {SANS, MONO}
        assert illustrator == svg.replace(SANS, "Arial").replace(MONO, "Courier New")
        # Illustrator reads one font name per element: only Arial and Courier New may appear.
        fonts = set(re.findall(r'font-family="([^"]*)"', illustrator))
        assert fonts == {"Arial", "Courier New"}, fonts

        # The PDF and the README preview were exported from this Illustrator SVG, together, by
        # figure.py without --svg-only, which records all three hashes.
        lines = [x.split() for x in (ROOT / "Figure1-v16-exports.txt").read_text(encoding="utf-8").splitlines()]
        assert [x[1] for x in lines] == ["Figure1-v16-illustrator.svg", "Figure1-v16.pdf", "Figure1-v16-preview.png"]
        assert lines[0][0] == hashlib.sha256(illustrator.encode("utf-8")).hexdigest(), "re-export: python figure.py"
        for digest, name in lines[1:]:
            assert sha(name) == digest, f"{name} is not the file exported with this SVG: python figure.py"
        pdf = (ROOT / "Figure1-v16.pdf").read_bytes()
        assert pdf.startswith(b"%PDF")
        assert set(re.findall(rb"/BaseFont /[A-Z]{6}\+([\w-]+)", pdf)) == PDF_FONTS, "the PDF must embed Arial and Courier New only"
        png = (ROOT / "Figure1-v16-preview.png").read_bytes()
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

        xml = ElementTree.parse(work / "Figure1-v16.svg")
        # Since 2026-12-24: Figure 1 is kmerseek's steps (a), κ as two bars (b) and pairs with a same-class run (c);
        # the supplementary SuppFig-alphabets holds only the example alphabets (its id panel-a, printed j).
        assert all(xml.find(f".//*[@id='panel-{p}']") is not None for p in "abc")
        # The figure's name is the last thing on the page, in a group of its own that nothing moves, hides or
        # covers. No other text on the three drawings names a figure.
        last = list(xml.getroot())[-1]
        assert last.attrib == {"id": "figure-name"} and len(last) == 1, last.attrib
        want = {"x": "1182", "y": "36", "font-family": SANS, "font-size": "16", "font-weight": "700", "fill": "#152d40", "text-anchor": "end"}
        assert (last[0].text, last[0].attrib) == ("Figure 1", want), (last[0].text, last[0].attrib)
        words = [(f, "".join(e.itertext()))
                 for f in ("Figure1-v16.svg", "SuppFig-alphabets.svg", "SuppFig-same-class.svg")
                 for e in ElementTree.parse(work / f).iter("{http://www.w3.org/2000/svg}text")]
        names = [w for w in words if re.search(r"\bfig(ure|\.)?\s*s?\d", w[1], re.I)]
        assert names == [("Figure1-v16.svg", "Figure 1")], names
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
            assert colours == [{"H": GOLD, "P": MID_TEAL}[c] for c in tiles], (name, colours)
            letters = [e.get("fill") for e in xml.find(f".//*[@id='step1-{name}']").findall(".//{*}text")]
            assert letters == [{"H": "#152d40", "P": "white"}[c] for c in tiles], (name, letters)

        trace = rows(work / "extension.tsv")
        # Read the drawing back: step 2 rows, ticks and crosses, the score line, and the step 3 labels.
        items = placed(xml.getroot())
        # Kmerseek's steps sit in one group; its positions below are in that group's coordinates.
        steps = xml.find(".//*[@id='kmerseek-row']")
        assert steps.attrib == {"id": "kmerseek-row", "transform": "translate(0 0)"}, f"panel a is moved or hidden: {steps.attrib}"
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
        for label in ["163–188", "139–164", "BH1 160–179", "BH1 136–155", "24 of 26 HP matches", "5 of 26 same amino acid", "S = 24 − 2 × 2 = 20", "1 shared 19-mer"]:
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

        # Panel a: every mark, in drawing order, as for panels b and c.
        for got, want in zip_longest(drawn_marks(steps), panel_a_marks(trace, proteins)):
            assert got == want, f"Figure 1a draws {got}, expected {want}"

        table = rows(ROOT / "sf1_pfam_class_agreement_by_identity.csv", ",")
        by_bin = {(r["alphabet"], r["identity_bin"]): r for r in table}
        bins = [b for b in dict.fromkeys(r["identity_bin"] for r in table) if b != "all"]
        # The mean over pairs of κ against κ of the mean shares, as in the legend: they part only for cys2.
        apart = {}
        for (a, b), r in by_bin.items():
            if b in bins:
                o_, c_, k_ = (float(r[w]) for w in ("observed_agreement", "chance_agreement", "kappa"))
                apart[a] = max(apart.get(a, 0), abs((o_ - c_) / (1 - c_) - k_))
        assert [a for a, d in apart.items() if d >= 0.003] == ["cys2"], apart
        cys = by_bin["cys2", "(0.2, 0.3]"]
        cys_20_30 = float(cys["kappa"]), (float(cys["observed_agreement"]) - float(cys["chance_agreement"])) / (1 - float(cys["chance_agreement"]))
        alphabets = list(dict.fromkeys(r["alphabet"] for r in table))
        assert len(bins) == 10 and len(alphabets) == 24
        ident = [float(by_bin["protein20", b]["mean_identity"]) * 100 for b in bins]
        colour = {"#152d40": "protein20", "#CC79A7": "hp_lehninger2", "#009E73": "dayhoff6"}
        close_line = lambda got, want: len(got) == len(want) and all(abs(u - w) < 0.006 and abs(v - z) < 0.006 for (u, v), (w, z) in zip(got, want))
        panel_b = xml.find(".//*[@id='panel-b']")
        # Supplementary figure: observed (solid) and chance (dashed) share for the three main alphabets, and
        # the κ bracket for HP at 20-30% identity, whose ends are the observed and chance shares of that bin.
        supp = ElementTree.parse(work / "SuppFig-same-class.svg")
        sl = [([tuple(map(float, q.split(","))) for q in e.get("points").split()], e.get("stroke"), e.get("stroke-dasharray"))
              for e in supp.getroot().iter() if e.tag.endswith("}polyline")]
        assert len(sl) == 6, len(sl)
        drawn = set()
        for pts, stroke, dash in sl:
            key = "chance_agreement" if dash not in (None, "none") else "observed_agreement"
            drawn.add((colour[stroke], key))
            want = [(70 + p * 4.9, 380 - float(by_bin[colour[stroke], b][key]) * 270) for p, b in zip(ident, bins)]
            assert close_line(pts, want), (colour[stroke], key)
        # Every main alphabet once observed and once chance: no line drawn twice, none missing.
        assert drawn == {(a, k) for a in colour.values() for k in ("observed_agreement", "chance_agreement")}, drawn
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
        # Panels g-i of the older figures/SuppFig1.pdf, which the Results text cites.
        ghi = {(r["panel"], r["alphabet_or_method"], r["source_or_cutoff"]): r["value"] for r in rows(ROOT / "suppfig1_ghi_values.csv", ",")}
        bits = {a: float(ghi["g", a, "Swiss-Prot 2026_03"]) for a in ("protein20", "dayhoff6", "hp_lehninger2", "cys2")}
        target = 7 * bits["protein20"]
        first_k = {a: math.ceil(target / bits[a] - 1e-9) for a in bits}  # the first whole k that reaches 7 protein20 letters
        for a, k in first_k.items():
            assert int(ghi["h", a, "first k reaching 29.18 bits"]) == k, (a, k)
        # The Results paragraph on bits per k-mer uses UniRef50 bits per letter (Olga, 2026-12-21).
        wide = {r["kmerseek_moltype"]: r for r in rows(ROOT / "bits_per_letter_wide.tsv")}
        u50 = {a: float(wide[a]["UniRef50 (2026_04)"]) for a in ("protein20", "dayhoff6", "hp_lehninger2", "cys2")}
        target_u50 = 7 * u50["protein20"]
        first_u50 = {a: math.ceil(round(target_u50 / u50[a], 9)) for a in u50}
        # Panels b and c: every mark, in drawing order, against the lists the tables give.
        page = xml.getroot()
        assert page.attrib == {"width": "183mm", "height": "153.41mm", "viewBox": "0 0 1200 1006"}, f"the page is {page.attrib}"
        background = (page[0].tag.split("}")[1], page[0].attrib, len(page[0]))
        assert background == ("rect", {"x": "0", "y": "0", "width": "1200", "height": "1006", "fill": "white"}, 0), f"the page's background is {background}"
        on_page = [(e.tag.split("}")[1], e.get("id") or e.get("transform")) for e in page]
        assert on_page == [("rect", None), ("g", "kmerseek-row"), ("g", "translate(18 506)"), ("g", "translate(618 506)"), ("g", "figure-name")], f"the page holds {on_page}"
        panel_c = xml.find(".//*[@id='panel-c']")
        for holder, panel, at_x in ((page[2], panel_b, 18), (page[3], panel_c, 618)):
            assert (holder.attrib, list(holder), panel.attrib) == ({"transform": f"translate({at_x} 506)"}, [panel], {"id": panel.get("id")}), f"{panel.get('id')} is moved or hidden"
        ink, grey, rose, purple, silver = "#152d40", "#465d6e", "#C4A5B5", "#8B7A9F", "#9aa5ad"
        words_at = lambda x, y, words, colour=ink, anchor="start", weight="400", size="15": mark("text", words, x=num(x), y=num(y), font_family=SANS, font_size=size, font_weight=weight, fill=colour, text_anchor=anchor)
        line_at = lambda x1, y1, x2, y2, colour, width, dash="none": mark("line", x1=num(x1), y1=num(y1), x2=num(x2), y2=num(y2), stroke=colour, stroke_width=width, stroke_dasharray=dash)
        bar_at = lambda x, y, width, height, colour: mark("rect", x=num(x), y=num(y), width=num(width), height=num(height), fill=colour)
        open_at = lambda x, y, width, height: mark("rect", x=num(x), y=num(y), width=num(width), height=num(height), fill="white", stroke=grey, stroke_width="1.2")
        # Panel b: one bar for HP and one for amino acids. 3.8 units are 1% of aligned positions.
        bin_b = "(0.2, 0.3]"
        want_b = [words_at(0, 36, "b", weight="700", size="18.5"), words_at(22, 36, "HP classes agree beyond chance more than amino acids do", weight="700", size="16"),
                  words_at(0, 60, f"{int(by_bin['protein20', bin_b]['n_pairs']):,} pairs from hand-curated Pfam-A 38.2 alignments, >20% to 30% identical", grey),
                  bar_at(0, 81, 28, 14, silver), words_at(36, 93, "Agree by chance"), bar_at(160, 81, 20, 14, rose), bar_at(182, 81, 20, 14, ink), words_at(210, 93, "Agree beyond chance"),
                  open_at(376, 84.5, 28, 7), words_at(412, 93, "Did not agree"), words_at(0, 121, "κ (Cohen’s kappa) = beyond chance / bracket (beyond chance + did not agree)")]
        bar = {}
        for a, y, name, fill, on in (("hp_lehninger2", 198, "HP (hydrophobic or polar)", rose, ink), ("protein20", 342, "Amino acids (protein20)", ink, "white")):
            o_, c_ = (100 * float(by_bin[a, bin_b][w]) for w in ("observed_agreement", "chance_agreement"))
            bar[a] = {"chance": c_, "beyond chance": o_ - c_, "did not agree": 100 - o_, "observed": o_, "possible beyond chance": 100 - c_}
            xo, xc = 3.8 * o_, 3.8 * c_
            want_b += [words_at(0, y - 44, name, weight="700", size="16"), open_at(xo, y + 12.5, 380 - xo, 9), bar_at(0, y, xc, 34, silver), words_at(xc / 2, y + 22, f"{c_:.1f}", anchor="middle"),
                       bar_at(xc, y, xo - xc, 34, fill), words_at((xc + xo) / 2, y + 22, f"{o_ - c_:.1f}", on, "middle", "700"),
                       line_at(xo, y - 18, xo, y, ink, "1.2"), words_at(xo + 6, y - 8, f"Observed {o_:.1f}%"),
                       line_at(xc, y + 48, 380, y + 48, ink, "1.2"), line_at(xc, y + 48, xc, y + 41, ink, "1.2"), line_at(380, y + 48, 380, y + 41, ink, "1.2"),
                       words_at((xc + 380) / 2, y + 66, f"{100 - c_:.1f} points", anchor="middle"),
                       words_at(392, y + 22, f"κ = {o_ - c_:.1f} / {100 - c_:.1f} = {(o_ - c_) / (100 - c_):.2f}", weight="700")]
        want_b.append(line_at(0, 424, 380, 424, grey, "1"))
        for p in range(0, 101, 20):
            want_b += [line_at(3.8 * p, 424, 3.8 * p, 429, grey, "1"), words_at(3.8 * p, 446, str(p), grey, "middle" if p else "start")]
        want_b.append(words_at(190, 468, "Aligned positions (%)", anchor="middle"))
        for got, want in zip_longest(drawn_marks(panel_b), want_b):
            assert got == want, f"Figure 1b draws {got}, expected {want}"
        # Panel c: each band's two edges are the shares of pairs with a run of at least the smallest and the largest k to test.
        run_rows = {(r["alphabet"], int(r["k"]), r["identity_bin"]): r for r in rows(ROOT / "fig1c_pairs_with_run_by_identity.tsv")}
        k_of = {r["alphabet"]: (int(r["k_min"]), int(r["k_max"])) for r in rows(ROOT / "ksizes_to_test_24_alphabets.tsv")}
        order = (("dayhoff6", purple), ("protein20", ink), ("hp_lehninger2", rose))
        band_fill = {ink: "#2b7bb9"}  # the amino-acid band is blue: a tint of its navy edges is grey, which means chance in b
        share = {(a, k): [100 * int(run_rows[a, k, b]["n_with_run"]) / int(run_rows[a, k, b]["n_pairs"]) for b in bins] for a, _ in order for k in k_of[a]}
        for (a, k), shares in share.items():
            assert all(abs(q - 100 * float(run_rows[a, k, b]["share"])) < 1e-3 for q, b in zip(shares, bins)), (a, k)
            assert all(run_rows[a, k, b]["n_pairs"] == by_bin[a, b]["n_pairs"] for b in bins), (a, k)
        x_c, y_c = lambda p: 70 + 4.8 * p, lambda q: 424 - 2.76 * q
        points = {key: [(x_c(p), y_c(100 * float(run_rows[key[0], key[1], b]["share"]))) for p, b in zip(ident, bins)] for key in share}
        xy = lambda pts: " ".join(f"{num(x)},{num(y)}" for x, y in pts)
        want_c = [words_at(0, 36, "c", weight="700", size="18.5"), words_at(22, 36, "[title: Olga]", weight="700", size="16"),
                  words_at(0, 60, f"{sum(int(by_bin['protein20', b]['n_pairs']) for b in bins):,} pairs from hand-curated Pfam-A 38.2 alignments, in 10-point identity bins", grey)]
        for x, a, fill, name in ((0, "protein20", ink, "Amino acids (protein20)"), (228, "dayhoff6", purple, f"dayhoff6 ({len(groups['dayhoff6'])} substitution groups)"), (507, "hp_lehninger2", rose, "HP")):
            want_c += [mark("rect", x=str(x), y="81", width="28", height="14", fill=band_fill.get(fill, fill), fill_opacity="0.25"), line_at(x, 81, x + 28, 81, fill, "2"), line_at(x, 95, x + 28, 95, fill, "2"),
                       words_at(x + 36, 93, name)]
        want_c.append(words_at(0, 121, "Upper edge: smallest k to test; lower edge: largest. Darker where bands overlap"))
        for q in range(0, 101, 20):
            want_c += [line_at(70, y_c(q), 550, y_c(q), "#d1dce2", "1"), words_at(60, y_c(q) + 5, str(q), grey, "end")]
        want_c += [words_at(x_c(p), 446, str(p), grey, "middle") for p in range(0, 101, 20)] + [words_at(310, 468, "Sequence identity of the pair (%)", anchor="middle")]
        want_c += in_group([words_at(0, 0, "Pairs with a same-class run", anchor="middle"), words_at(0, 18, "of at least k (%)", anchor="middle")], transform=f"translate(8,{y_c(50)}) rotate(-90)")
        for a, fill in order:
            want_c.append(mark("polygon", points=xy(points[a, k_of[a][0]] + points[a, k_of[a][1]][::-1]), fill=band_fill.get(fill, fill), fill_opacity="0.25"))
        want_c += [mark("polyline", points=xy(points[a, k]), fill="none", stroke=fill, stroke_width="2", stroke_linejoin="round", stroke_dasharray="none") for a, fill in order for k in k_of[a]]
        # Each k label sits at the end of a 20-unit line from its own edge, in the edge's colour.
        for a, end, height_, side in (("dayhoff6", 0, 50, -1), ("protein20", 0, 68, 1), ("dayhoff6", 1, 48, -1), ("protein20", 1, 12, 1), ("hp_lehninger2", 0, 72, 1), ("hp_lehninger2", 1, 24, 1)):
            pts, y = points[a, k_of[a][end]], y_c(height_)
            step = next(((p, q) for p, q in zip(pts, pts[1:]) if q[1] <= y <= p[1]), None)
            assert step, f"the {a} curve for k = {k_of[a][end]} never crosses {height_}%, the height of its label"
            (x1, y1), (x2, y2) = step
            at = x1 + (y1 - y) / (y1 - y2) * (x2 - x1)
            want_c.append(line_at(at, y, at + 20 * side, y, dict(order)[a], "2"))
            want_c.append(words_at(at + 25 * side, y + 5, f"k = {k_of[a][end]}", anchor="start" if side > 0 else "end", weight="700"))
        for got, want in zip_longest(drawn_marks(panel_c), want_c):
            assert got == want, f"Figure 1c draws {got}, expected {want}"
        # The values table holds every plotted value of b and c, and nothing else.
        want_values = [("b", a, part, "", bin_b, by_bin[a, bin_b]["mean_identity"], by_bin[a, bin_b]["n_pairs"], f"{q:.4f}") for a in bar for part, q in bar[a].items()]
        want_values += [("c", a, part, str(k), b, run_rows[a, k, b]["mean_identity"], run_rows[a, k, b]["n_pairs"], f"{100 * float(run_rows[a, k, b]['share']):.4f}")
                        for a, _ in order for k, part in zip(k_of[a], ("smallest k to test", "largest k to test")) for b in bins]
        values = rows(work / "Figure1-v16-values.tsv")
        assert list(values[0]) == ["panel", "alphabet", "part", "k", "identity_bin", "mean_identity", "n_pairs", "percent"], f"Figure1-v16-values.tsv has the columns {list(values[0])}"
        assert [tuple(r.values()) for r in values] == want_values, "Figure1-v16-values.tsv does not hold what panels b and c draw"
        # The Results paragraph says Swiss-Prot and human frequencies give the same three lengths, and quotes cys2's.
        first_db = {c: {a: math.ceil(round(7 * float(wide["protein20"][c]) / float(wide[a][c]), 9)) for a in u50}
                    for c in ("Swiss-Prot (2026_03)", "Human (2026_03)")}
        for c, got_k in first_db.items():
            assert {a: got_k[a] for a in ("protein20", "dayhoff6", "hp_lehninger2")} == {"protein20": 7, "dayhoff6": 13, "hp_lehninger2": 30}, (c, got_k)
            assert all(got_k[a] == first_u50[a] for a in ("protein20", "dayhoff6", "hp_lehninger2")), (c, got_k)
        assert first_db["Swiss-Prot (2026_03)"] == first_k, first_db  # the same lengths as panel h of the older figures/SuppFig1.pdf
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
        collision = {a: float(s24[a]["bits_swissprot"]) for a in ("hp_lehninger2", "cys2")}
        assert 9 <= bits["hp_lehninger2"] / bits["cys2"] < 10  # "nearly tenfold"
        HP, AA = bar["hp_lehninger2"], bar["protein20"]
        # The numbers the legend, Results and README quote, against the tables, each as often as the text uses it.
        def agreement_pct(alphabet, part):
            """Mean observed or chance agreement, in percent of aligned positions, at >20% to 30% identity."""
            return 100 * float(by_bin[alphabet, "(0.2, 0.3]"][f"{part}_agreement"])

        above_chance = {a: f"{agreement_pct(a, 'observed') - agreement_pct(a, 'chance'):.0f}" for a in ("hp_lehninger2", "protein20")}
        assert len(set(above_chance.values())) == 1, f"results.md gives one number of points above chance for both: {above_chance}"
        kappa_ratios = {a: float(by_bin[a, "(0.2, 0.3]"]["kappa"]) / float(by_bin["protein20", "(0.2, 0.3]"]["kappa"]) for a in hps}
        assert all(round(x) == 2 for x in kappa_ratios.values()), f"results.md says an HP alphabet approximately doubles κ, but a ratio does not round to 2: {kappa_ratios}"
        identity20 = 100 * float(by_bin["protein20", "(0.2, 0.3]"]["mean_identity"])
        assert f"{identity20:.1f}" == f"{agreement_pct('protein20', 'observed'):.1f}", f"results.md calls amino acid agreement the mean identity, which is {identity20:.1f}%"
        gain_hp = [k - float(by_bin["protein20", "(0.2, 0.3]"]["kappa"]) for k in hp20]
        quoted = {
            "caption.md": {
                "CED-9 163–181 and BCL2 139–157": 1, "CED-9 163–188 and BCL2 139–164": 1, "CED-9 160–179 and BCL2 136–155": 1,
                f"{n_match} matches minus two for each of the {WORDS[n_mismatch]} mismatches": 1, f"with the {WORDS[len(hps)]} HP alphabets as one shaded range and a line for each of the others": 2,
                "24 share their HP class": 1, "five share their amino acid": 1, "the extension adds seven more": 1, "In the kept region the HP letters are bold on their class colour, H dark on gold and P white on teal.": 1, "5 of the 20 positions (25%) have the same amino acid in both proteins and 18 (90%) have the same HP class": 1,
                f"at most {ceil3(width_pairs)} wide": 1, f"at most {ceil3(width_family)} wide": 1,
                f"level at {len(seed)} across the seed": 1, f"kept {len(kept)}-residue region": 1, "each mismatch subtracts two": 1,
                f"the last {179 - seed[0] + 1} residues of each BH1 motif and the {WORDS[seed[-1] - 179]} after it": 1,
                ", ".join(sorted(LEHNINGER_H))[:-3] + " and Y are hydrophobic": 1,
                ", ".join(sorted(LEHNINGER_P))[:-3] + " and T are polar": 1,
                f"Here one {k_of['hp_lehninger2'][0]}-residue HP k-mer matches exactly": 1, 
                f"from the one {k_of['hp_lehninger2'][0]}-residue stretch (k-mer) that matches in the hydrophobic–polar (HP) alphabet, with k = {k_of['hp_lehninger2'][0]}, the smallest k to test for this alphabet": 1,
                # Typed here, from kmerseek v0.6.0: README.md (300 human proteins, k = 19; BCL2_HUMAN extended: region_evalue 32.1), scripts/evalue_columns_ced9.sbatch (cut-offs off), src/rust/main.rs (defaults).
                f"The Kmerseek 0.6.0 README reports the same kept region, CED-9 {kept[0]['CED9']}–{kept[-1]['CED9']}, from a search at k = 19 of 300 human proteins (UniProt's results for BCL2), run with Kmerseek's cut-offs off": 1,
                "This pair is found by a single shared k-mer, and its E-value in that search is 32.1": 1,
                "Kmerseek's defaults ask for at least two shared k-mers and for an E-value of at most 10, so either one alone would leave BCL2 out": 1,
                "Rose marks the Lehninger HP alphabet in all three panels": 1,
                "**b, Hydrophobic–polar classes agree beyond chance more than amino acids do.**": 1,
                f"the {int(by_bin['protein20', bin_b]['n_pairs']):,} pairs of sequences that have at least {MIN_POSITIONS} aligned positions and are more than 20% and at most 30% identical": 1,
                "The pairs are from Pfam-A 38.2 seed alignments": 1, f"up to {WORDS[PER_FAMILY]} random pairs per family": 1, "0 is the agreement expected by chance, and 1 is every aligned position in the same class": 1,
                f"{AA['chance']:.1f} and {AA['beyond chance']:.1f} do not add up to {AA['observed']:.1f}": 1,
                f"{HP['chance']:.1f}% for Lehninger HP and {AA['chance']:.1f}% for the 20 amino acids": 1,
                f"{HP['beyond chance']:.1f} points for HP and {AA['beyond chance']:.1f} for amino acids": 1,
                f"{HP['beyond chance']:.1f} / {HP['possible beyond chance']:.1f} = {HP['beyond chance'] / HP['possible beyond chance']:.2f} for HP and {AA['beyond chance']:.1f} / {AA['possible beyond chance']:.1f} = {AA['beyond chance'] / AA['possible beyond chance']:.2f} for amino acids": 1,
                f"for HP the mean over pairs is {float(by_bin['hp_lehninger2', bin_b]['kappa']):.3f} and the ratio of the two means drawn here is {HP['beyond chance'] / HP['possible beyond chance']:.3f}": 1,
                f"The two ways to average differ by less than 0.003 in every identity bin for every alphabet but cys2, the control, which only separates cysteine from the other 19 amino acids ({cys_20_30[0]:.3f} against {cys_20_30[1]:.3f} in this bin)": 1,  # apart, above
                f"the {int(by_bin['protein20', 'all']['n_pairs']):,} seed-alignment pairs with at least {MIN_POSITIONS} aligned positions": 1,
                "Share of the pairs in an identity bin that have a run of at least k": 1,
                "Each line joins ten 10-point identity bins, each placed at the mean identity of its pairs": 1,
                f"{int(by_bin['protein20', bins[0]]['n_pairs'])} at 10% identity or less, {int(by_bin['protein20', bins[8]]['n_pairs'])} above 80% and at most 90%, and {int(by_bin['protein20', bins[9]]['n_pairs'])} above 90%": 1,
                "from the smallest k to test for an alphabet (upper edge) to the largest (lower edge)": 1,
                "CED-9 and BCL2 are not among these pairs": 1, f"Pfam's Bcl-2 model ({p20['family'].split('.')[0]}) with hmmalign": 1,
                f"{k_of['protein20'][0]} to {k_of['protein20'][1]} for protein20 (the 20 amino acids), {k_of['dayhoff6'][0]} to {k_of['dayhoff6'][1]} for dayhoff6 (Dayhoff's {WORDS[len(groups['dayhoff6'])]} substitution groups) and {k_of['hp_lehninger2'][0]} to {k_of['hp_lehninger2'][1]} for Lehninger HP": 1,
                f"At more than 20% and at most 30% identity, {share['hp_lehninger2', k_of['hp_lehninger2'][0]][2]:.1f}% of pairs have an HP run of at least {k_of['hp_lehninger2'][0]}. By comparison, {share['protein20', k_of['protein20'][0]][2]:.1f}% have an identical run of at least {k_of['protein20'][0]} amino acids and {share['dayhoff6', k_of['dayhoff6'][0]][2]:.1f}% have a dayhoff6 run of at least {k_of['dayhoff6'][0]}": 1,
                f"the longest HP run there is {lehn['longest_run']} positions, not {len(seed)}": 1,
            },
            "results.md": {
                f"{float(by_bin['protein20', '(0.2, 0.3]']['kappa']):.3f} for amino acid": 1,
                f"{int(by_bin['protein20', '(0.2, 0.3]']['n_pairs']):,} divergent": 2,
                f"we compared {len({a for a, _ in by_bin})} amino acid alphabets on Pfam-A 38.2 seed alignments. From up to {WORDS[PER_FAMILY]} random pairs per family, we kept those that shared more than 20% and at most 30% sequence identity across at least {MIN_POSITIONS} aligned standard-residue positions": 1,
                "approximately doubles": 2, "Merging amino acids into fewer classes makes chance matches more common": 1,
                "We worked out chance agreement for each pair from the residues each sequence has at the aligned positions": 1,
                "Cohen’s κ, the share of the possible agreement above chance that was reached": 1,
                f"It averaged {agreement_pct('hp_lehninger2', 'chance'):.1f}% of positions in the Lehninger HP alphabet (hydrophobic: {''.join(sorted(LEHNINGER_H))}; polar: {''.join(sorted(LEHNINGER_P))}) and {agreement_pct('protein20', 'chance'):.1f}% for the 20 amino acids ([Fig. 1b])": 1,
                f"Observed agreement was {agreement_pct('hp_lehninger2', 'observed'):.1f}% in Lehninger HP and {agreement_pct('protein20', 'observed'):.1f}% for amino acids, which is the pairs’ mean sequence identity ([Fig. 1b])": 1,
                f"Both are about {above_chance['protein20']} percentage points above chance": 1,
                f"chance leaves only {100 - agreement_pct('hp_lehninger2', 'chance'):.1f} points to gain in Lehninger HP, against {100 - agreement_pct('protein20', 'chance'):.1f} for amino acids ([Fig. 1b])": 1,
                f"Calculated for each pair and then averaged, κ was {float(by_bin['hp_lehninger2', '(0.2, 0.3]']['kappa']):.3f} in Lehninger HP": 1,
                f"Across all {WORDS[len(hps)]} HP alphabets, mean κ ranged from {min(hp20):.3f} to {max(hp20):.3f}, which is {min(gain_hp):.2f} to {max(gain_hp):.2f} above that of amino acids ([Supplementary Fig. S1f] and [Supplementary Fig. S2b])": 1,
                f"When all {int(by_bin['protein20', 'all']['n_pairs']):,} sampled pairs with at least {MIN_POSITIONS} such positions, at any identity, were grouped into 10-point identity bins, mean κ was higher in Lehninger HP than for amino acids in every bin ([Supplementary Fig. S1f])": 1,
                f"at {float(lehn['observed_agreement']) * 100:.0f}% of aligned Bcl-2 domain positions": 2,
                f"only {float(p20['seqid_ali']) * 100:.0f}% of their amino acids": 2,
                f"{round(float(lehn['observed_agreement']) * n_cols)} of {n_cols} positions": 1,
                f"against {float(lehn['chance_agreement']) * 100:.0f}% expected by chance": 1,
                f"{float(p20['seqid_ali']) * 100:.1f}% of the amino acids": 1,
                "five share their amino acid": 1, "at least 24 matching positions": 1,
                f"{int(cys20['n_pairs']) - int(cys20['n_kappa_defined']):,} pairs": 1, f"other {int(cys20['n_kappa_defined']):,} pairs": 1,
                f"{bits['hp_lehninger2']:.3f} bits per letter": 1, f"{bits['cys2']:.3f} bits per letter": 1,
                f"only {p_cys * 100:.2f}% of Swiss-Prot residues": 1, f"{target:.2f} bits": 1, f"{target_u50:.2f} bits": 1,  # the note on the older panel h (Swiss-Prot); the Results paragraph (UniRef50)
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
                f"one {len(seed)}-residue HP k-mer": 1, f"extends this match by {WORDS[len(kept) - len(seed)]} residues": 1, f"In the resulting {len(kept)}-residue region": 1,
                f"a {len(seed)}-residue seed extended by {WORDS[len(kept) - len(seed)]} residues always has at least {n_match} matching positions": 1,
                f"ends {WORDS[kept_ends[1] - 179]} residues beyond": 1,
                f"at {first_u50['hp_lehninger2'] - 1} residues": 1, "nearly tenfold": 2,
                f"HP {collision['hp_lehninger2']:.3f} and cys2 {collision['cys2']:.3f} chance-match bits per letter": 1,
                f"k* for cys2, {int(s24['cys2']['kstar'])} residues": 1,
            },
            "README.md": {
                "163–181": 1, "X-drop stops at 155 and 194": 1, "CED-9 163–188 and BCL2 139–164": 1, "S = 20": 1,
                f"sha256 {sha('sf1_pfam_class_agreement_by_identity.csv')[:8]}…": 1, f"sha256 {sha('sf1_ced9_bcl2_pfam_pair.csv')[:8]}…": 1,
                f"sha256 {sha('suppfig1_ghi_values.csv')[:8]}…": 1, f"k = {k_of['hp_lehninger2'][0]} is the smallest k to test for this alphabet": 1,
                f"the one shared {k_of['hp_lehninger2'][0]}-mer at CED-9 {seed[0]} is the exact {len(seed)}-residue seed": 1,
                f"sha256 {sha('fig1c_pairs_with_run_by_identity.tsv')[:8]}…": 1,
                f"−{2} per mismatch, and stops once the score is more than 8 below its best": 1,
            },
        }
        # Square brackets in the legend mark wording Olga has not accepted yet. They are left out here, so she can remove any pair of
        # them; a bracket without its partner fails. A reference number such as [12] is left out whole,
        # so brackets around provisional wording must hold at least one word, not only a whole number.
        caption = re.sub(r" ?\[\d+(?:[,–-] ?\d+)*\]", "", (ROOT / "caption.md").read_text(encoding="utf-8"))
        for at_line, words_ in enumerate(caption.splitlines(), 1):
            alone = re.search(r".{0,40}[\[\]].{0,40}", re.sub(r"\[([^\[\]]*)\]", r"\1", words_))
            assert not alone, f"caption.md line {at_line} has a square bracket without its partner, or one pair inside another: {alone[0]!r}"
        caption = re.sub(r"[\[\]]", "", caption)
        def unbracketed(text):
            """The text without the square brackets round a provisional figure number, so that Olga can remove any pair of them."""
            return re.sub(r"\[((?:Supplementary )?Fig\. [^\]]*)\]", r"\1", text)

        for name, phrases in quoted.items():
            text = caption if name == "caption.md" else (ROOT / name).read_text(encoding="utf-8")
            for phrase, expected_times in phrases.items():
                found = times(unbracketed(phrase), unbracketed(text))
                assert found == expected_times, f"{name} says {phrase!r} {found} times, expected {expected_times}"
        legend = caption.splitlines()  # lines 1, 3 and 5 are panels a, b and c
        for line, start in ((1, "The drawing is worked out on this one pair"), (1, "Rose marks"), (3, "Each bar is all aligned positions"), (3, "Grey is the agreement expected by chance"), (3, "Cohen's κ is"),
                            (5, "Each band runs from"), (5, "the longest HP run there is")):
            assert start in legend[line - 1], f"caption.md line {line} no longer says {start!r}"
    # The text under "## Results", up to the next "##" heading.
    results = re.search(r"(?ms)^## Results\b[^\n]*\n(.*?)(?=^## |\Z)", (ROOT / "results.md").read_text(encoding="utf-8"))
    print_citation_order(results[1] if results else "")
    print("Verified Figure 1 v16: SVGs and tables rebuild identically; exports, HP classes and quoted numbers checked.")


if __name__ == "__main__":
    main()
