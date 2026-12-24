#!/usr/bin/env python3
"""Put together Supplementary Fig. 1 (one page, panels a-g) and Supplementary Fig. 2 (a-c).

Layout, both 7.2 inches wide (a to d as Olga set them on 2026-12-22;
e beside them and f on this page at her request of 2026-12-24):

    Fig. 1, row 1   a classes   c same class by chance   d k-mers in three databases, sizes to test
                    e the sizes to test in bits per k-mer
            below, left    b the eight HP alphabets residue by residue
                           g chance hits, observed / expected from the E-value
            below, right   f kappa of all 24 alphabets, on a sequence identity axis
    Fig. 2          a what kappa measures, as two bars
            below   b pairs per bin, above c gain over the 20 amino acids, on one sequence
                    identity axis

Each panel is drawn by its own script; this one only places them:

    python scripts/sf1_pfam_class_agreement_figure_by_identity.py
        its CSVs: Fig. 1 c (chance) and Fig. 2 b-c (kappa, gap, with its draw())
    python scripts/plot_suppfig1_bits_range.py      Fig. 1 e's table, for its legend and test
    python scripts/plot_suppfig1_24.py --sf1        figures/suppfig1_acde.svg
    python scripts/plot_suppfig1_bottom.py --sf1    figures/suppfig1_hp_residues_half.svg
    python scripts/plot_suppfig1_kappa.py           figures/suppfig1_kappa.svg
    python scripts/plot_suppfig1_ghi.py --sf1       figures/suppfig1_evalue_half.svg
    python scripts/plot_suppfig2_kappa_explained.py figures/suppfig2_kappa_explained.svg

The by-identity script comes first, because panel c reads its chance CSV.

Writes docs/figure1/SuppFig1.{svg,pdf,png} and docs/figure1/SuppFig2.{svg,pdf,png}, the PNGs
at 300 dpi. Needs inkscape. No input file is changed.
"""

from __future__ import annotations

import hashlib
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
ROW_GAP_MM = 1.2  # 2.5 until the row with panel e needed a taller key (2026-12-24)
SF2_GAP_MM = 2.5  # below Supplementary Fig. 2a, whose axis title ends its drawing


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


def inkscape(svg: Path, out: Path, *options: str) -> None:
    # A fixed date, so that two exports are the same file. Inkscape ignores "0".
    env = dict(os.environ, SOURCE_DATE_EPOCH="1")
    # Inkscape can fail and still exit 0, so an older file must not be left to pass as new.
    out.unlink(missing_ok=True)
    subprocess.run(
        ["inkscape", str(svg), *options, f"--export-filename={out}"],
        check=True,
        env=env,
    )
    if not out.exists():
        raise SystemExit(f"STOP: Inkscape wrote no {out}")


def shrink(png: Path) -> None:
    import shrink_png  # the repo's pre-commit hook quantises PNGs the same way

    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)


def supp_fig_1() -> None:
    top, b, f, g = (
        (FIG / f"suppfig1_{name}.svg").read_text(encoding="utf-8")
        for name in ("acde", "hp_residues_half", "kappa", "evalue_half")
    )
    w_top, h_top = size_pt(top)
    w_b, h_b = size_pt(b)
    w_f, h_f = size_pt(f)
    w_g, h_g = size_pt(g)
    for name, w in [
        ("a, c, d, e", w_top),
        ("b and f", w_b + w_f),
        ("g and f", w_g + w_f),
    ]:
        if abs(w - PAGE_W) > 0.01:
            raise SystemExit(
                f"STOP: panel {name} is {w:.2f} pt wide, the page is {PAGE_W} pt"
            )
    gap = ROW_GAP_MM * PT
    if h_b + gap + h_g - h_f > 0.01:
        raise SystemExit("STOP: panels b and g are taller than f, beside them")
    y_b = h_top + gap
    parts = [
        nest(top, 0, 0, w_top, h_top, "acde_"),
        nest(b, 0, y_b, w_b, h_b, "b_"),
        nest(f, w_b, y_b, w_f, h_f, "f_"),
        nest(g, 0, y_b + h_b + gap, w_g, h_g, "g_"),
    ]
    write_page(parts, y_b + h_f, F1 / "SuppFig1.svg", "Supplementary Figure 1")


def write_page(parts: list[str], height: float, out: Path, name: str) -> None:
    """One 7.2 inch wide page as .svg, .pdf and .png (300 dpi), its name at the lower left."""
    if height > MAX_H:
        raise SystemExit(
            f"STOP: {out.name} is {height / 72:.2f} inches tall, the limit is 9.7"
        )
    head = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{PAGE_W:.3f}pt" height="{height:.3f}pt" viewBox="0 0 {PAGE_W:.3f} {height:.3f}">'
    )
    white = '<rect width="100%" height="100%" fill="white"/>'
    label = (
        f'<text x="2" y="{height - 3:.3f}" font-family="Arial" font-size="7px" '
        f'font-weight="bold">{name}</text>'
    )
    out.write_text(
        "\n".join([head, white, *parts, label, "</svg>\n"]), encoding="utf-8"
    )
    inkscape(out, out.with_suffix(".pdf"), "--export-type=pdf")
    inkscape(out, out.with_suffix(".png"), "--export-type=png", "--export-dpi=300")
    shrink(out.with_suffix(".png"))
    print(f"wrote {out} .pdf .png ({PAGE_W / 72:.2f} x {height / 72:.2f} inches)")


def by_identity_svg() -> str:
    """Panels b-c of Fig. 2, drawn from the CSVs their script wrote (its own output is PDF
    and PNG only, with the letters a and b)."""
    import matplotlib as mpl
    import plot_suppfig1_24 as s1
    import plot_suppfig2_kappa_explained as kappa_explained
    import polars as pl
    import sf1_pfam_class_agreement_figure_by_identity as by_id

    kappa, gap = (
        pl.read_csv(f"{by_id.STEM}_{name}.csv", infer_schema_length=None)
        for name in ("kappa", "gap")
    )
    s1.check_fonts()
    buffer = io.StringIO()
    with by_id.five_point_subscripts():
        # the 20 amino acids in panel a's colour, which is Figure 1's
        by_id.STYLES["protein20"]["color"] = kappa_explained.COLOUR["protein20"]
        fig = by_id.draw(kappa, gap, by_id.choose_texts(kappa, gap), letters="bc")
        with mpl.rc_context(
            {"savefig.bbox": "standard", "svg.fonttype": "none", "svg.hashsalt": "sf2"}
        ):
            fig.savefig(buffer, format="svg", metadata={"Date": None})
    svg = s1.join_letters(buffer.getvalue())
    smallest = min(float(px) for px in re.findall(r"font[^;\"]*?([\d.]+)px", svg))
    if smallest < 4.999:
        raise SystemExit(f"STOP: Supplementary Fig. 2 has text at {smallest:g} pt")
    return svg


def supp_fig_2() -> None:
    a = (FIG / "suppfig2_kappa_explained.svg").read_text(encoding="utf-8")
    bc = by_identity_svg()
    w_a, h_a = size_pt(a)
    w_bc, h_bc = size_pt(bc)
    for name, w in (("a", w_a), ("b and c", w_bc)):
        if w > PAGE_W:
            raise SystemExit(
                f"STOP: panel {name} is {w:.2f} pt wide, the page is {PAGE_W} pt"
            )
    y_bc = h_a + SF2_GAP_MM * PT
    write_page(
        [nest(a, 0, 0, w_a, h_a, "a_"), nest(bc, 0, y_bc, w_bc, h_bc, "bc_")],
        y_bc + h_bc,
        F1 / "SuppFig2.svg",
        "Supplementary Figure 2",
    )


if __name__ == "__main__":
    supp_fig_1()
    supp_fig_2()
    # tests/test_suppfig_legends.py compares the six committed files with these
    names = [f"SuppFig{i}.{ext}" for i in "12" for ext in ("svg", "pdf", "png")]
    (F1 / "SuppFig-pages.sha256").write_text(
        "".join(
            f"{hashlib.sha256((F1 / n).read_bytes()).hexdigest()}  {n}\n" for n in names
        )
    )
