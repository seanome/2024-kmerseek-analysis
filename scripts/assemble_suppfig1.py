#!/usr/bin/env python3
"""Assemble the older supplementary figure, figures/SuppFig1, into one PDF, one preview PNG and one legend file.

Pages, each drawn by its own script (this script draws nothing):
  1. panels a-e (plot_suppfig1_24.py) with panel m under them (plot_suppfig1_bottom.py)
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
    cd figures
    rm -f suppfig1_24_alphabets.pdf suppfig1_24_alphabets.png
    export SOURCE_DATE_EPOCH=1
    inkscape suppfig1_24_alphabets.svg --export-type=pdf --export-filename=suppfig1_24_alphabets.pdf
    inkscape suppfig1_24_alphabets.svg --export-type=png --export-dpi=450 --export-filename=suppfig1_24_alphabets.png
    python ../scripts/shrink_png.py suppfig1_24_alphabets.png
    shasum -a 256 suppfig1_24_alphabets.{svg,pdf,png} > suppfig1_24_alphabets.sha256
The rm is there because Inkscape can fail without an error status and leave the old file.
tests/test_suppfig_legends.py compares the three files with the sha256 list. Panel m redraws the
same but for a 0.4 mm shift of its count column.

The legend is written first, so it is made even where Inkscape or pdfunite is missing.
"""
from __future__ import annotations

import hashlib
import os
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


def page1(tmp: Path) -> Path:
    top = (FIG / "suppfig1_24_alphabets.svg").read_text(encoding="utf-8")
    bottom = (FIG / "suppfig1_24_alphabets_m.svg").read_text(encoding="utf-8")
    (w1, h1), (w2, h2) = svg_size(top), svg_size(bottom)
    assert abs(w1 - w2) < 0.5, (w1, w2)
    # Nested sizes in plain user units (= pt here): a "pt" unit inside would be scaled again by 4/3.
    def place(t, y):
        t = re.sub(r'(<svg[^>]*?\s(?:width|height)=")([\d.]+)pt"', r'\1\2"', inner(t), count=1)
        t = re.sub(r'(<svg[^>]*?\s(?:width|height)=")([\d.]+)pt"', r'\1\2"', t, count=1)
        return re.sub(r"<svg", f'<svg x="0" y="{y:.3f}"', t, count=1)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'width="{w1:.3f}pt" height="{h1 + h2:.3f}pt" viewBox="0 0 {w1:.3f} {h1 + h2:.3f}">\n'
           f'<rect width="100%" height="100%" fill="white"/>\n{place(top, 0)}\n{place(bottom, h1)}\n</svg>\n')  # fmt: skip
    out = FIG / "SuppFig1-page1.svg"
    out.write_text(svg, encoding="utf-8")
    pdf = tmp / "page1.pdf"
    # A fixed date, so that two exports are the same file. Inkscape ignores "0".
    env = dict(os.environ, SOURCE_DATE_EPOCH="1")
    subprocess.run(["inkscape", str(out), "--export-type=pdf", f"--export-filename={pdf}"], check=True, env=env)
    subprocess.run(["inkscape", str(out), "--export-type=png", "--export-dpi=300",
                    f"--export-filename={tmp / 'page1.png'}"], check=True, env=env)  # fmt: skip
    return pdf


def legend() -> str:
    a_i = (FIG / "suppfig1_24_alphabets_caption.md").read_text(encoding="utf-8").strip()
    bottom = (FIG / "suppfig1_24_alphabets_m_caption.md").read_text(encoding="utf-8").strip()
    f1 = (F1 / "caption.md").read_text(encoding="utf-8")
    heading = "**Supplementary Fig. S1j."
    if heading not in f1:
        raise SystemExit(f"docs/figure1/caption.md has no {heading!r}: give panel j's heading here")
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
    assert len(parts) == 2, f"{path}: no single /ID in the trailer"
    head = data[:-2000] + parts[0]
    digest = hashlib.md5(head + parts[1]).hexdigest().encode()
    path.write_bytes(head + b"/ID [<%s> <%s>] " % (digest, digest) + parts[1])


def main() -> None:
    (FIG / "SuppFig1_caption.md").write_text(legend(), encoding="utf-8")
    from PIL import Image  # not at the top: the test of legend() runs without Pillow

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pdfs = [page1(tmp)] + [p.with_suffix(".pdf") for p in PAGES[1:]]
        subprocess.run(["pdfunite", *map(str, pdfs), str(OUT.with_suffix(".pdf"))], check=True)
        fix_pdf_id(OUT.with_suffix(".pdf"))
        pngs = [tmp / "page1.png"] + [p.parent / f"{p.name}{'-preview' if p.parent == F1 else ''}.png" for p in PAGES[1:]]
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
        sheet.save(OUT.parent / f"{OUT.name}-preview.png", optimize=True)
        import shrink_png  # the repo pre-commit hook quantises PNGs the same way

        png = OUT.parent / f"{OUT.name}-preview.png"
        small = shrink_png.shrink_png_bytes(png.read_bytes())
        if small is not None:
            png.write_bytes(small)
    print("wrote", OUT.with_suffix(".pdf"), OUT.parent / f"{OUT.name}-preview.png", FIG / "SuppFig1_caption.md")


if __name__ == "__main__":
    main()
