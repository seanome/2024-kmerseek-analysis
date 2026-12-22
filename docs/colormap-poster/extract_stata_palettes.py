"""Read the palette colours out of Stata `colorpalette` SVGs into stata_palettes.json.

Usage: python extract_stata_palettes.py tabold.svg hcldiv.svg hclseq.svg
Each swatch goes to the row label nearest to it in y; within a row, order is left to right.
"""

import json
import re
import sys
from pathlib import Path

out = {}
for svg in map(Path, sys.argv[1:]):
    text = svg.read_text()
    labels = {
        name: float(y)
        for y, name in re.findall(
            r'<text x="[\d.]+" y="([\d.]+)"[^>]*text-anchor="end">([^<]+)<', text
        )
    }
    boxes = {
        pid: tuple(map(float, xy))
        for pid, *xy in re.findall(
            r'<path id="(\w+)" d="M([\d.]+) ([\d.]+) .*?L[\d.]+ [\d.]+ L[\d.]+ ([\d.]+) ',
            text,
        )
    }
    rows = {name: [] for name in labels}
    for pid, colour in re.findall(
        r'<use xlink:href="#(\w+)" style="(?:stroke:none;)?fill:(#[0-9A-F]{6})', text
    ):
        x, top, bottom = boxes[pid]
        middle = (top + bottom) / 2
        rows[min(labels, key=lambda n: abs(labels[n] - middle))].append((x, colour))
    out[svg.stem] = {name: [c for _, c in sorted(row)] for name, row in rows.items()}
Path(__file__).with_name("stata_palettes.json").write_text(
    json.dumps(out, indent=1) + "\n"
)
for stem, rows in out.items():
    print(stem, {name: len(row) for name, row in rows.items()})
