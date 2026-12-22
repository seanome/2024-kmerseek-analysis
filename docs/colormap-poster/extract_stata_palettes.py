"""Read the palette colours out of Stata `colorpalette` SVGs into stata_palettes.json.

Usage: python extract_stata_palettes.py tabold.svg hcldiv.svg hclseq.svg
All three files are needed, under these names. Each swatch goes to the row label nearest to
its middle in y; within a row, order is left to right.

The SVGs were drawn in Stata 17 with `colorpalette`, from Ben Jann's packages `palettes` and
`colrspace` (on SSC), and are not in this repo. The HCL colours can be made again without
them: each row is one palette, such as `colorpalette HCL blues`, at its default of 15
colours. The settings behind them are in github.com/benjann/colrspace.
"""

import json
import re
import sys
from pathlib import Path

# File -> the number of colours in each of its rows, top to bottom
ROW_LENGTHS = {"tabold": [10, 20, 20, 20], "hcldiv": [15] * 7, "hclseq": [15] * 13}


def read_rows(svg):
    text = svg.read_text(encoding="utf-8")
    labels = {
        name: float(y)
        for y, name in re.findall(
            r'<text x="[\d.]+" y="([\d.]+)"[^>]*text-anchor="end">([^<]+)<', text
        )
    }
    if not labels:
        sys.exit(f"{svg}: no row labels found; nothing written")
    # Each swatch path is: M left top, L left top, L right top, L right bottom, ...
    boxes = {
        pid: tuple(map(float, xy))
        for pid, *xy in re.findall(
            r'<path id="(\w+)" d="M([\d.]+) ([\d.]+) (?:L[\d.]+ [\d.]+ ){2}L[\d.]+ ([\d.]+) ',
            text,
        )
    }
    rows = {name: [] for name in labels}
    for pid, colour in re.findall(
        r'<use xlink:href="#(\w+)" style="(?:stroke:none;)?fill:(#[0-9A-Fa-f]{6})',
        text,
    ):
        x, top, bottom = boxes[pid]
        middle = (top + bottom) / 2
        nearest = min(labels, key=lambda n: abs(labels[n] - middle))
        rows[nearest].append((x, colour.upper()))
    return {name: [c for _, c in sorted(row)] for name, row in rows.items()}


if __name__ == "__main__":
    svgs = {Path(arg).stem: Path(arg) for arg in sys.argv[1:]}
    if len(sys.argv) != 4 or set(svgs) != set(ROW_LENGTHS):
        sys.exit(__doc__)
    out = {stem: read_rows(svgs[stem]) for stem in ROW_LENGTHS}
    for stem, rows in out.items():
        lengths = {name: len(row) for name, row in rows.items()}
        print(stem, lengths)
        if list(lengths.values()) != ROW_LENGTHS[stem]:
            sys.exit(f"{stem}: expected {ROW_LENGTHS[stem]} colours; nothing written")
    Path(__file__).with_name("stata_palettes.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
