#!/usr/bin/env python3
"""Assemble the older supplementary figure, figures/SuppFig1, into one PDF, one preview PNG and one legend file.

Pages (this script draws nothing; the script that drew each is in parentheses):
  1. panels a-e (figures/suppfig1_24_alphabets.svg as committed; plot_suppfig1_24.py no longer
     writes that file) with panel m under them (plot_suppfig1_bottom.py)
  2. panel f (sf1_pfam_class_agreement.py)
  3. panels g-i (plot_suppfig1_ghi.py)
  4. panel j (docs/figure1/figure.py, SuppFig-alphabets)
  5. panel k (docs/figure1/figure.py, SuppFig-same-class)
  6. panel l (plot_suppfig1_l.py)
Page 1 is joined as SVG and exported with Inkscape; the pages are joined with pdfunite
(poppler). The legend is the a-i, m and l legend files, the panel j text of
docs/figure1/caption.md and docs/figure1/SuppFig-same-class_caption.md (panel k), copied, so
each text keeps one source.

This is the older figure. Its panels a-f are kept as committed: their scripts were changed
later and now draw them with other colours, another row order or more marks than their legends
describe. They match the scripts at commit dadfd970, except that nullomer was changed to
nullpeptide in figures/suppfig1_24_alphabets.svg and its PDF and PNG were exported again
(PR 287):
    (cd figures &&
    command rm -f suppfig1_24_alphabets.pdf suppfig1_24_alphabets.png &&
    export SOURCE_DATE_EPOCH=1 &&
    inkscape suppfig1_24_alphabets.svg --export-type=pdf --export-filename=suppfig1_24_alphabets.pdf &&
    inkscape suppfig1_24_alphabets.svg --export-type=png --export-dpi=450 --export-filename=suppfig1_24_alphabets.png &&
    python ../scripts/shrink_png.py suppfig1_24_alphabets.png &&
    shasum -a 256 suppfig1_24_alphabets.{svg,pdf,png} > suppfig1_24_alphabets.sha256) &&
    python scripts/assemble_suppfig1.py
The rm is there because Inkscape can fail without an error status and leave the old file.
The parentheses keep the folder and the date out of your shell.
Panel m redraws the same but for a 0.4 mm shift of its count column.

figures/SuppFig1.sha256 lists the files of the other panels, page 1 as joined, and the PDF and
preview made from all pages.
tests/test_suppfig_legends.py compares both sha256 lists with the files.

The legend is written first, so it is made even where Inkscape or pdfunite is missing. The other
files are written at the end, and only if every listed file is there, so a step that fails
leaves them as they were.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "figures"
F1 = REPO / "docs/figure1"
OUT = FIG / "SuppFig1"
PAGES = [None, FIG / "suppfig1_24_alphabets_f", FIG / "suppfig1_24_alphabets_ghi",
         F1 / "SuppFig-alphabets", F1 / "SuppFig-same-class",
         FIG / "suppfig1_24_alphabets_l"]  # fmt: skip


def svg_size(text: str) -> tuple[float, float]:
    m = re.search(r'<svg[^>]*\swidth="([\d.]+)(pt|mm)?"[^>]*\sheight="([\d.]+)(pt|mm)?"', text)
    scale = {"pt": 1.0, "mm": 72 / 25.4, None: 1.0}
    return float(m.group(1)) * scale[m.group(2)], float(m.group(3)) * scale[m.group(4)]


def inner(text: str) -> str:
    """The SVG element with its XML header and doctype removed."""
    return text[text.index("<svg"):]


def page1_svg() -> str:
    top = (FIG / "suppfig1_24_alphabets.svg").read_text(encoding="utf-8")
    bottom = (FIG / "suppfig1_24_alphabets_m.svg").read_text(encoding="utf-8")
    (w1, h1), (w2, h2) = svg_size(top), svg_size(bottom)
    if abs(w1 - w2) >= 0.5:
        raise SystemExit(f"STOP: panels a-e are {w1:g} pt wide and panel m {w2:g} pt; no page joined")
    # Nested sizes in plain user units (= pt here): a "pt" unit inside would be scaled again by 4/3.
    def place(t, y):
        t = re.sub(r'(<svg[^>]*?\s(?:width|height)=")([\d.]+)pt"', r'\1\2"', inner(t), count=1)
        t = re.sub(r'(<svg[^>]*?\s(?:width|height)=")([\d.]+)pt"', r'\1\2"', t, count=1)
        return re.sub(r"<svg", f'<svg x="0" y="{y:.3f}"', t, count=1)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w1:.3f}pt" height="{h1 + h2:.3f}pt" viewBox="0 0 {w1:.3f} {h1 + h2:.3f}">\n'
            f'<rect width="100%" height="100%" fill="white"/>\n{place(top, 0)}\n{place(bottom, h1)}\n</svg>\n')  # fmt: skip


def page1(tmp: Path) -> Path:
    from assemble_suppfig1_suppfig2 import inkscape  # stops when Inkscape writes no file

    svg = tmp / "page1.svg"
    svg.write_text(page1_svg(), encoding="utf-8")
    inkscape(svg, tmp / "page1.pdf", "--export-type=pdf")
    inkscape(svg, tmp / "page1.png", "--export-type=png", "--export-dpi=300")
    return tmp / "page1.pdf"


def legend() -> str:
    a_i = (FIG / "suppfig1_24_alphabets_caption.md").read_text(encoding="utf-8").strip()
    bottom = (FIG / "suppfig1_24_alphabets_m_caption.md").read_text(encoding="utf-8").strip()
    f1 = (F1 / "caption.md").read_text(encoding="utf-8")
    heading = "**Supplementary Fig. S1j."
    if heading not in f1:
        raise SystemExit(f"docs/figure1/caption.md has no {heading!r}: put its present heading of panel j in scripts/assemble_suppfig1.py")
    start = f1.index(heading)
    panel_j = f1[start:f1.index("\n---", start)].strip()
    panel_k = (F1 / "SuppFig-same-class_caption.md").read_text(encoding="utf-8").strip()
    panel_l = (FIG / "suppfig1_24_alphabets_l_caption.md").read_text(encoding="utf-8").strip()
    return ("<!-- Written by scripts/assemble_suppfig1.py; edit the source files it names. -->\n\n"
            f"# Older supplementary figure (figures/SuppFig1.pdf)\n\n"
            "The paper's Supplementary Fig. 1 is docs/figure1/SuppFig1.pdf. This older figure is kept for its other "
            f"panels.\n\n{a_i}\n\n{bottom}\n\n{panel_j}\n\n{panel_k}\n\n{panel_l}\n")  # fmt: skip


def fix_pdf_id(path: Path) -> None:
    """Replace pdfunite's file ID, which follows the clock, by one made from the content."""
    data = path.read_bytes()
    parts = re.split(rb"/ID \[.*?\] (?=/Root )", data[-2000:], flags=re.S)
    if len(parts) != 2:
        raise SystemExit("STOP: pdfunite wrote a trailer that fix_pdf_id cannot read; figures/SuppFig1.pdf not changed")
    head = data[:-2000] + parts[0]
    digest = hashlib.md5(head + parts[1]).hexdigest().encode()
    path.write_bytes(head + b"/ID [<%s> <%s>] " % (digest, digest) + parts[1])


def preview(page: Path) -> Path:
    return page.parent / f"{page.name}{'-preview' if page.parent == F1 else ''}.png"


def joined_files() -> list[Path]:
    """The panels of every page but a-e, which have their own list, then page 1 as joined, and the PDF and preview."""
    m = FIG / "suppfig1_24_alphabets_m"
    pages = [f for p in [m, *PAGES[1:]] for f in (p.with_suffix(".svg"), p.with_suffix(".pdf"), preview(p))]
    return [*pages, FIG / "SuppFig1-page1.svg", OUT.with_suffix(".pdf"), FIG / "SuppFig1-preview.png"]


def checksums() -> str:
    return "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(REPO)}\n" for f in joined_files())


def main() -> None:
    (FIG / "SuppFig1_caption.md").write_text(legend(), encoding="utf-8")
    missing = [str(f) for f in joined_files()[:-3] if not f.exists()]
    if missing:
        raise SystemExit(f"STOP: missing {', '.join(missing)}; only the legend was written")
    from PIL import Image  # not at the top: the test of legend() runs without Pillow

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pdfs = [page1(tmp)] + [p.with_suffix(".pdf") for p in PAGES[1:]]
        subprocess.run(["pdfunite", *map(str, pdfs), str(tmp / "joined.pdf")], check=True)
        fix_pdf_id(tmp / "joined.pdf")
        pngs = [tmp / "page1.png"] + [preview(p) for p in PAGES[1:]]
        ims = [Image.open(p).convert("RGB") for p in pngs]
        width = max(i.width for i in ims)
        # Pages at their printed widths: the 89 mm page stays half as wide as the 183 mm ones.
        widths_pt = [svg_size(Path(str(p.with_suffix(".svg"))).read_text(encoding="utf-8"))[0] if p else 518.74
                     for p in PAGES]  # fmt: skip
        scaled = [i.resize((round(width * w / max(widths_pt)), round(i.height * width * w / max(widths_pt) / i.width)))
                  for i, w in zip(ims, widths_pt)]  # fmt: skip
        gap = 60
        sheet = Image.new("RGB", (width, sum(i.height for i in scaled) + gap * (len(scaled) - 1)), "white")
        y = 0
        for i in scaled:
            sheet.paste(i, (0, y))
            y += i.height + gap
        sheet.save(tmp / "preview.png", optimize=True)
        import shrink_png  # the repo pre-commit hook quantises PNGs the same way

        png = (tmp / "preview.png").read_bytes()
        png = shrink_png.shrink_png_bytes(png) or png
        (FIG / "SuppFig1-page1.svg").write_bytes((tmp / "page1.svg").read_bytes())
        OUT.with_suffix(".pdf").write_bytes((tmp / "joined.pdf").read_bytes())
        (FIG / "SuppFig1-preview.png").write_bytes(png)
    OUT.with_suffix(".sha256").write_text(checksums())
    print("wrote", *joined_files()[-3:], OUT.with_suffix(".sha256"), FIG / "SuppFig1_caption.md")


if __name__ == "__main__":
    main()
