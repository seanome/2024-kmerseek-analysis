#!/usr/bin/env python3
"""Put together Supplementary Fig. 1 (one page, panels a-f) and Supplementary Fig. 2.

Layout, 7.2 inches wide (2026-12-22):

    row 1   a classes   b chance-match bits per letter   c possible k-mers, k to test, k*
    row 2   d the eight HP alphabets residue by residue | e same class against identity
    row 3   f chance hits, observed / expected from the E-value

Each panel is drawn by its own script; this one only places the SVGs side by side:

    python scripts/plot_suppfig1_24.py --sf1                   figures/suppfig1_abc.svg
    python scripts/plot_suppfig1_bottom.py --sf1               figures/suppfig1_hp_residues_half.svg
    python scripts/plot_suppfig1_ghi.py --sf1                  figures/suppfig1_evalue_full_width.svg
    python scripts/sf1_pfam_class_agreement_figure.py --sf2    figures/suppfig2_class_agreement_by_identity.svg

Panel e is docs/figure1/SuppFig-same-class-illustrator.svg (written by docs/figure1/figure.py),
placed as it is at 80% of its size. Only its panel letter changes, and "H/P" would become
"HP" if the file had any.

Writes docs/figure1/SuppFig1.{svg,pdf,png} and docs/figure1/SuppFig2.{svg,pdf,png}, the PNGs
at 300 dpi. Needs inkscape for the PDF of Fig. 1 and for both PNGs. No input file is changed.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
FIG = REPO / "figures"
F1 = REPO / "docs/figure1"
PT = 72 / 25.4  # points per mm
PAGE_W = 7.2 * 72  # points
MAX_H = 9.7 * 72
ROW_GAP_MM = 2.5
E_SCALE = 0.8  # panel e: 15-unit text is 6.5 pt at full size, 5.2 pt at 80%
E_LETTER_UNITS = 18.5  # its panel letter, 8 pt at full size


def size_pt(svg: str) -> tuple[float, float]:
    """Width and height of an SVG whose root gives them in pt or mm."""
    root = re.search(r"<svg[^>]*>", svg).group(0)
    out = []
    for name in ("width", "height"):
        value, unit = re.search(rf'\b{name}="([\d.]+)(pt|mm)"', root).groups()
        out.append(float(value) * (PT if unit == "mm" else 1))
    return out[0], out[1]


def nest(svg: str, x: float, y: float, w: float, h: float, prefix: str) -> str:
    """The SVG as a nested <svg> at x, y (pt) with size w x h. Its ids get a prefix, so
    two panels cannot share a clip path."""
    root = re.search(r"<svg[^>]*>", svg).group(0)
    view = re.search(r'viewBox="([^"]+)"', root).group(1)
    body = svg[svg.index(root) + len(root) : svg.rindex("</svg>")]
    body = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}\1"', body)
    body = re.sub(r"url\(#([^)]+)\)", rf"url(#{prefix}\1)", body)
    body = re.sub(r'xlink:href="#([^"]+)"', rf'xlink:href="#{prefix}\1"', body)
    return (
        f'<svg x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" viewBox="{view}">'
        f"{body}</svg>"
    )


def panel_e() -> str:
    svg = (F1 / "SuppFig-same-class-illustrator.svg").read_text(encoding="utf-8")
    letter = re.compile(
        r'(<text x="4" y="30" [^>]*?)font-size="18\.5"([^>]*font-weight="700"[^>]*>)k(</text>)'
    )
    if len(letter.findall(svg)) != 1:
        raise SystemExit("STOP: panel e's letter was not found exactly once")
    # the letter stays 8 pt after the panel is placed at E_SCALE
    svg = letter.sub(rf'\1font-size="{E_LETTER_UNITS / E_SCALE:.3f}"\2e\3', svg)
    print("panel e: 'H/P' replaced", svg.count("H/P"), "times")
    return svg.replace("H/P", "HP")


def inkscape(svg: Path, out: Path, *options: str) -> None:
    env = dict(os.environ, SOURCE_DATE_EPOCH="0")
    subprocess.run(
        ["inkscape", str(svg), *options, f"--export-filename={out}"],
        check=True,
        env=env,
    )


def shrink(png: Path) -> None:
    import shrink_png  # the repo's pre-commit hook quantises PNGs the same way

    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)


def supp_fig_1() -> None:
    abc = (FIG / "suppfig1_abc.svg").read_text(encoding="utf-8")
    d = (FIG / "suppfig1_hp_residues_half.svg").read_text(encoding="utf-8")
    e = panel_e()
    f = (FIG / "suppfig1_evalue_full_width.svg").read_text(encoding="utf-8")
    gap = ROW_GAP_MM * PT
    w_abc, h_abc = size_pt(abc)
    w_d, h_d = size_pt(d)
    w_e, h_e = (v * E_SCALE for v in size_pt(e))
    w_f, h_f = size_pt(f)
    for name, w in [("a-c", w_abc), ("f", w_f), ("d", 2 * w_d)]:
        if abs(w - PAGE_W) > 0.01:
            raise SystemExit(
                f"STOP: panel {name} is {w:.2f} pt wide, the page is {PAGE_W} pt"
            )
    y2 = h_abc + gap
    y3 = y2 + max(h_d, h_e) + gap
    height = y3 + h_f
    if height > MAX_H:
        raise SystemExit(
            f"STOP: Supplementary Fig. 1 is {height / 72:.2f} inches tall, the limit is 9.7"
        )
    x_e = PAGE_W / 2 + (PAGE_W / 2 - w_e) / 2  # centred in the right half
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{PAGE_W:.3f}pt" height="{height:.3f}pt" viewBox="0 0 {PAGE_W:.3f} {height:.3f}">\n'
        '<rect width="100%" height="100%" fill="white"/>\n'
        + nest(abc, 0, 0, w_abc, h_abc, "abc_") + "\n"
        + nest(d, 0, y2, w_d, h_d, "d_") + "\n"
        + nest(e, x_e, y2, w_e, h_e, "e_") + "\n"
        + nest(f, 0, y3, w_f, h_f, "f_") + "\n</svg>\n"
    )  # fmt: skip
    out = F1 / "SuppFig1.svg"
    out.write_text(svg, encoding="utf-8")
    inkscape(out, out.with_suffix(".pdf"), "--export-type=pdf")
    inkscape(out, out.with_suffix(".png"), "--export-type=png", "--export-dpi=300")
    shrink(out.with_suffix(".png"))
    print(f"wrote {out} .pdf .png ({PAGE_W / 72:.2f} x {height / 72:.2f} inches)")


def supp_fig_2() -> None:
    stem = FIG / "suppfig2_class_agreement_by_identity"
    out = F1 / "SuppFig2.svg"
    for ext in (".svg", ".pdf"):  # matplotlib's own files, text kept as text
        out.with_suffix(ext).write_bytes(stem.with_suffix(ext).read_bytes())
    w, h = size_pt(out.read_text(encoding="utf-8"))
    if abs(w - PAGE_W) > 0.01:
        raise SystemExit(
            f"STOP: Supplementary Fig. 2 is {w:.2f} pt wide, the page is {PAGE_W} pt"
        )
    inkscape(out, out.with_suffix(".png"), "--export-type=png", "--export-dpi=300")
    shrink(out.with_suffix(".png"))
    print(f"wrote {out} .pdf .png ({w / 72:.2f} x {h / 72:.2f} inches)")


if __name__ == "__main__":
    supp_fig_1()
    supp_fig_2()
