"""Assemble main Figure 1 v15 from its two finished panel files.

Panel a (CED-9 vs BCL2) goes on top at full width; panels b and c (Pfam agreement
against sequence identity) go under it. Each input is placed as a nested <svg> with
its own viewBox, so it is scaled uniformly and nothing inside it is redrawn.
Inkscape writes the PDF and the 600 dpi PNG.

Run from the repo root:
    python scripts/assemble_figure1_v15.py
"""

import hashlib
import re
import subprocess
from pathlib import Path

from lxml import etree

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "figures" / "Figure1-v15"
INKSCAPE = "/Applications/Inkscape.app/Contents/MacOS/inkscape"
SVG_NS = "http://www.w3.org/2000/svg"
PAGE_W_MM = 183.0
MM_PER_PT = 25.4 / 72

# (commit, path) of each finished panel file. The file is read from the working tree
# when it is there. The commit is where it was made: read_panel compares the
# working-tree file with the copy at that commit and warns if they differ, and reads
# the file from that commit when it is not in the working tree. Keep the commit current.
PANELS = [
    ("a", "38d46e4a", "docs/figure1/Figure1a-v15.svg"),
    ("bc", "43a2c656", "figures/sf1_pfam_class_agreement_vs_identity_v4.svg"),
]


def size_mm(value: str) -> float:
    """Convert an SVG width or height ("183mm", "518.74pt") to mm."""
    m = re.fullmatch(r"([\d.]+)(mm|pt)", value)
    if not m:
        raise ValueError(f"unexpected SVG size {value!r}")
    return float(m.group(1)) * (1.0 if m.group(2) == "mm" else MM_PER_PT)


def blob_hash(data: bytes) -> str:
    """Return the git blob hash of `data` (what `git hash-object` prints)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_panel(commit: str, path: str) -> tuple[bytes, str]:
    """Return the panel file's bytes and where they came from.

    Reads the working-tree file if it exists. Otherwise reads it from `commit`, which
    must be in this clone (it may be missing after a squash merge or before the PR that
    made it is fetched).

    The returned source text ends with the git blob hash of the bytes used. When the
    working-tree file is used, it is compared with the copy at `commit`, and a warning
    is printed if the two differ or if `commit` cannot be read.
    """
    file = REPO / path
    if file.exists():
        raw = file.read_bytes()
        used = blob_hash(raw)
        listed = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{commit}:{path}"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        if listed.returncode != 0:
            print(
                f"WARNING: {path} was read from the working tree, and commit {commit} "
                f"cannot be read, so the file was not compared with that commit."
            )
        elif listed.stdout.strip() != used:
            print(
                f"WARNING: {path} in the working tree (blob {used[:8]}) differs from "
                f"the copy at commit {commit} (blob {listed.stdout.strip()[:8]}). "
                f"Update PANELS and figures/Figure1-v15_notes.md to the commit that "
                f"made this file."
            )
        return raw, f"{path} (working tree, blob {used[:8]})"
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=REPO, capture_output=True
    )
    if result.returncode != 0:
        raise SystemExit(
            f"{path} is not in the working tree and commit {commit} cannot be read "
            f"({result.stderr.decode().strip()}). Check out or fetch the branch that "
            f"holds {path}."
        )
    return result.stdout, f"{commit}:{path} (blob {blob_hash(result.stdout)[:8]})"


def main() -> None:
    page_h = 0.0
    nested = []
    for name, commit, path in PANELS:
        raw, source = read_panel(commit, path)
        root = etree.fromstring(raw, etree.XMLParser(remove_blank_text=False))
        w_mm, h_mm = size_mm(root.get("width")), size_mm(root.get("height"))
        vb = [float(v) for v in root.get("viewBox").split()]
        # Uniform scale: printed width becomes 183 mm, height follows the same factor.
        scale = PAGE_W_MM / w_mm
        h_page = h_mm * scale
        root.set("x", "0")
        root.set("y", f"{page_h:.4f}")
        root.set("width", f"{PAGE_W_MM:g}")
        root.set("height", f"{h_page:.4f}")
        root.set("preserveAspectRatio", "xMinYMin meet")
        root.set("id", f"panel-file-{name}")
        print(
            f"{name}: {source} {w_mm:.3f} x {h_mm:.3f} mm, viewBox {vb[2]:g} x {vb[3]:g},"
            f" scale on paper {scale:.4f}, placed at y = {page_h:.3f} mm"
        )
        nested.append(root)
        page_h += h_page
    page = etree.Element(
        f"{{{SVG_NS}}}svg",
        nsmap={None: SVG_NS, "xlink": "http://www.w3.org/1999/xlink"},
        width=f"{PAGE_W_MM:g}mm",
        height=f"{page_h:.3f}mm",
        viewBox=f"0 0 {PAGE_W_MM:g} {page_h:.4f}",
        version="1.1",
    )
    for root in nested:
        page.append(root)
    svg = OUT.with_suffix(".svg")
    svg.write_bytes(etree.tostring(page, xml_declaration=True, encoding="utf-8"))
    print(f"page {PAGE_W_MM:g} x {page_h:.3f} mm -> {svg}")
    subprocess.run([INKSCAPE, str(svg), f"--export-filename={OUT}.pdf"], check=True)
    subprocess.run(
        [
            INKSCAPE,
            str(svg),
            f"--export-filename={OUT}.png",
            "--export-dpi=600",
            "--export-background=white",
            "--export-background-opacity=1",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
