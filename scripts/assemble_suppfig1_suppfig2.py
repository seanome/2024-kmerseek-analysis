#!/usr/bin/env python3
"""Put together Supplementary Fig. 1 (one page, panels a-f: a-d above e and f) and Supplementary Fig. 2.

Layout, both 7.2 inches wide (2026-12-22):

    Fig. 1, row 1   a classes   b same class by chance   c chance-match bits per letter
                    d possible k-mers, k to test, k*
            row 2   e the eight HP alphabets residue by residue | f same class against identity
    Fig. 2, left    a class agreement, b pairs, c gain over the 20 amino acids, all three
                    on one sequence identity axis
            right   d class agreement against chance agreement, pairs at >20-30% identity
            below   e chance hits, observed / expected from the E-value

Each panel is drawn by its own script; this one only places them:

    python scripts/plot_suppfig1_24.py --sf1        figures/suppfig1_abcd.svg
    python scripts/plot_suppfig1_bottom.py --sf1    figures/suppfig1_hp_residues_half.svg
    python scripts/plot_suppfig1_ghi.py --sf2       figures/suppfig2_evalue_full_width.svg
    python scripts/sf1_pfam_class_agreement_figure_by_identity.py
        its CSVs: Fig. 1 b (chance) and Fig. 2 a-d (kappa, gap, scatter, with its draw())

Panel f of Fig. 1 is docs/figure1/SuppFig-same-class-illustrator.svg (written by docs/figure1/figure.py),
placed as it is at 80% of its size. Only its panel letter changes, and "H/P" would become
"HP" if the file had any.

Writes docs/figure1/SuppFig1.{svg,pdf,png} and docs/figure1/SuppFig2.{svg,pdf,png}, the PNGs
at 300 dpi. Needs inkscape. No input file is changed.
"""

from __future__ import annotations

import io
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
F_SCALE = 0.8  # panel f: 15-unit text is 6.5 pt at full size, 5.2 pt at 80%
F_LETTER_UNITS = 18.5  # its panel letter, 8 pt at full size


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


def panel_f() -> str:
    svg = (F1 / "SuppFig-same-class-illustrator.svg").read_text(encoding="utf-8")
    letter = re.compile(
        r'(<text x="4" y="30" [^>]*?)font-size="18\.5"([^>]*font-weight="700"[^>]*>)k(</text>)'
    )
    if len(letter.findall(svg)) != 1:
        raise SystemExit("STOP: panel f's letter was not found exactly once")
    # the letter stays 8 pt after the panel is placed at F_SCALE
    svg = letter.sub(rf'\1font-size="{F_LETTER_UNITS / F_SCALE:.3f}"\2f\3', svg)
    print("panel f: 'H/P' replaced", svg.count("H/P"), "times")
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
    top = (FIG / "suppfig1_abcd.svg").read_text(encoding="utf-8")
    e = (FIG / "suppfig1_hp_residues_half.svg").read_text(encoding="utf-8")
    f = panel_f()
    w_top, h_top = size_pt(top)
    w_e, h_e = size_pt(e)
    w_f, h_f = (v * F_SCALE for v in size_pt(f))
    for name, w in [("a-d", w_top), ("e", 2 * w_e)]:
        if abs(w - PAGE_W) > 0.01:
            raise SystemExit(
                f"STOP: panel {name} is {w:.2f} pt wide, the page is {PAGE_W} pt"
            )
    y2 = h_top + ROW_GAP_MM * PT
    x_f = PAGE_W / 2 + (PAGE_W / 2 - w_f) / 2  # centred in the right half
    parts = [
        nest(top, 0, 0, w_top, h_top, "abcd_"),
        nest(e, 0, y2, w_e, h_e, "e_"),
        nest(f, x_f, y2, w_f, h_f, "f_"),
    ]
    write_page(parts, y2 + max(h_e, h_f), F1 / "SuppFig1.svg")


def write_page(parts: list[str], height: float, out: Path) -> None:
    """One 7.2 inch wide page as .svg, .pdf and .png (300 dpi)."""
    if height > MAX_H:
        raise SystemExit(
            f"STOP: {out.name} is {height / 72:.2f} inches tall, the limit is 9.7"
        )
    head = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{PAGE_W:.3f}pt" height="{height:.3f}pt" viewBox="0 0 {PAGE_W:.3f} {height:.3f}">'
    )
    white = '<rect width="100%" height="100%" fill="white"/>'
    out.write_text("\n".join([head, white, *parts, "</svg>\n"]), encoding="utf-8")
    inkscape(out, out.with_suffix(".pdf"), "--export-type=pdf")
    inkscape(out, out.with_suffix(".png"), "--export-type=png", "--export-dpi=300")
    shrink(out.with_suffix(".png"))
    print(f"wrote {out} .pdf .png ({PAGE_W / 72:.2f} x {height / 72:.2f} inches)")


def by_identity_svg() -> str:
    """Panels a-d of Fig. 2, drawn from the CSVs their script wrote (its own output is PDF
    and PNG only)."""
    import matplotlib as mpl
    import polars as pl
    import sf1_pfam_class_agreement_figure_by_identity as by_id

    kappa, gap, scatter = (
        pl.read_csv(f"{by_id.STEM}_{name}.csv", infer_schema_length=None)
        for name in ("kappa", "gap", "scatter")
    )
    fig = by_id.draw(kappa, gap, scatter, by_id.choose_texts(kappa, gap))
    buffer = io.StringIO()
    with mpl.rc_context(
        {"savefig.bbox": "standard", "svg.fonttype": "none", "svg.hashsalt": "sf2"}
    ):
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue()


def supp_fig_2() -> None:
    abcd = by_identity_svg()
    e = (FIG / "suppfig2_evalue_full_width.svg").read_text(encoding="utf-8")
    w_abcd, h_abcd = size_pt(abcd)
    w_e, h_e = size_pt(e)
    if w_abcd > PAGE_W or abs(w_e - PAGE_W) > 0.01:
        raise SystemExit(
            f"STOP: panels are {w_abcd:.2f} and {w_e:.2f} pt wide, the page is {PAGE_W} pt"
        )
    y2 = h_abcd + 2 * ROW_GAP_MM * PT
    parts = [
        nest(abcd, 0, 0, w_abcd, h_abcd, "abcd_"),
        nest(e, 0, y2, w_e, h_e, "e_"),
    ]
    write_page(parts, y2 + h_e, F1 / "SuppFig2.svg")


if __name__ == "__main__":
    supp_fig_1()
    supp_fig_2()
