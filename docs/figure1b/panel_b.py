"""Draw Figure 1b: bits per letter of four kmerseek alphabets in five protein databases.

Reads bits_per_letter.tsv and alphabets_v060.tsv (written by entropy.py and
extract_alphabets.py) and writes, in this folder:

    Figure1b_bits_per_letter_uniref_swissprot_human.svg   editable text (fonts not outlined)
    Figure1b_bits_per_letter_uniref_swissprot_human.pdf   vector, Arial embedded as TrueType
    Figure1b_bits_per_letter_uniref_swissprot_human.png   600 dpi, 256-colour palette
    Figure1b_labels.tsv                                   every printed value and its source
    render/<dataset>.tsv                                  amino_acid, count for the v5 figure.py

Top: the residue classes of each alphabet (the v5 class key, hydrophobic gold, polar blue).
Bottom: one column per alphabet, one row per database, bars on one shared linear axis from
0 to log2(20) = 4.322 bits, each bar its unrounded value with the value printed to three
decimals past the tip.

    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python3 -I panel_b.py
"""

import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "notebooks"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import pubfig as pf  # noqa: E402

STEM = "Figure1b_bits_per_letter_uniref_swissprot_human"
DATASETS = ["UniRef100", "UniRef90", "UniRef50", "Swiss-Prot", "Human"]
# Display name, kmerseek moltype, what the classes are, bar colour (the panel c colours).
ALPHABETS = [
    ("Protein20", "protein20", "Residue identity", "#152d40"),
    ("Dayhoff6", "dayhoff6", "Substitution groups", "#007961"),
    ("H/P", "hp_lehninger2", "Hydrophobic vs. polar", "#7044a5"),
    ("Cys2", "cys2", "Cysteine vs. other", "#b34b30"),
]
GOLD, BLUE = "#f6b846", "#1672a0"  # hydrophobic, polar: the v5 class key
BOX_FILLS = ("#e5edf1", "#d0dee6")  # alternate class boxes, no meaning beyond "next class"
AXIS_MAX = math.log2(20)  # 4.322 bits, the most any 20-letter code can carry
WIDTH_MM, HEIGHT_MM = pf.TWO_COLUMN_MM, 64


def read_bits(path: Path) -> tuple[dict[tuple[str, str], float], dict[str, str]]:
    bits, release = {}, {}
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            bits[row["dataset"], row["alphabet"]] = float(row["bits_per_letter"])
            release[row["dataset"]] = row["release"]
    return bits, release


def read_classes(path: Path) -> dict[str, list[str]]:
    classes: dict[str, list[str]] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            classes.setdefault(row["alphabet"], []).append(row["residues"])
    return classes


def label(value: float) -> str:
    return f"{value:.3f}"


def mm_axes(fig, left, bottom, width, height):
    """Axes placed in millimetres from the figure's bottom-left corner."""
    return fig.add_axes([left / WIDTH_MM, bottom / HEIGHT_MM, width / WIDTH_MM, height / HEIGHT_MM])


def draw(folder: Path = HERE) -> list[list[str]]:
    bits, release = read_bits(folder / "bits_per_letter.tsv")
    classes = read_classes(folder / "alphabets_v060.tsv")
    pf.use_style()
    fig = plt.figure(figsize=(WIDTH_MM * pf.MM, HEIGHT_MM * pf.MM))
    # One canvas in mm for text and the class key.
    canvas = mm_axes(fig, 0, 0, WIDTH_MM, HEIGHT_MM)
    canvas.set_xlim(0, WIDTH_MM)
    canvas.set_ylim(0, HEIGHT_MM)
    canvas.axis("off")

    canvas.text(1, HEIGHT_MM - 1, "b", fontsize=8, fontweight="bold", va="top")
    canvas.text(5, HEIGHT_MM - 1.2, "Amino acid alphabets and the information in one letter",
                fontweight="bold", va="top")

    # Class key: one row per alphabet. The swatch is the bar colour used below.
    row_h, top = 4.6, HEIGHT_MM - 7.5
    letter_w, pad = 1.55, 1.3
    for i, (name, mol, what, colour) in enumerate(ALPHABETS):
        y = top - i * row_h
        canvas.add_patch(Rectangle((1, y - 1.3), 2.6, 2.6, color=colour, lw=0))
        canvas.text(4.6, y, name, fontweight="bold", va="center")
        canvas.text(20, y, what, va="center")
        x = 47
        for j, group in enumerate(classes[mol]):
            w = len(group) * letter_w + pad
            if mol == "hp_lehninger2":
                fill, text_colour = (GOLD, "black") if j == 0 else (BLUE, "white")
            else:
                fill, text_colour = BOX_FILLS[j % 2], "black"
            canvas.add_patch(Rectangle((x, y - 1.75), w, 3.5, color=fill, lw=0))
            canvas.text(x + w / 2, y, group, family="monospace", fontweight="bold",
                        ha="center", va="center", color=text_colour)
            x += w + 0.4
        if mol == "hp_lehninger2":
            canvas.text(x + 1.5, y, "gold = hydrophobic (H), blue = polar (P)", va="center")

    # Bars: four columns on one shared 0 to 4.322 axis.
    rows_bottom, row_step = 12.5, 4.3
    rows_top = rows_bottom + row_step * len(DATASETS)
    label_w, col_w, axis_w = 27.0, 39.0, 28.0  # mm; axis_w / AXIS_MAX = mm per bit
    for r, ds in enumerate(DATASETS):
        y = rows_top - (r + 0.5) * row_step
        canvas.text(1, y, f"{ds} ({release[ds]})", va="center")
    printed = []
    for c, (name, mol, _, colour) in enumerate(ALPHABETS):
        left = label_w + c * col_w
        ax = mm_axes(fig, left, rows_bottom, axis_w, rows_top - rows_bottom)
        ax.set_xlim(0, AXIS_MAX)
        ax.set_ylim(len(DATASETS), 0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 2, 4])
        ax.set_xticklabels(["0", "2", "4"])
        for t in (0, 2, 4):
            ax.axvline(t, color="#d1dce2", lw=0.3, zorder=0)
        ax.patch.set_alpha(0)
        canvas.add_patch(Rectangle((left, rows_top + 1.9), 2.6, 2.6, color=colour, lw=0))
        canvas.text(left + 3.6, rows_top + 3.2, name, fontweight="bold", va="center")
        for r, ds in enumerate(DATASETS):
            v = bits[ds, mol]
            ax.barh(r + 0.5, v, height=0.62, left=0, color=colour, lw=0)
            text = label(v)
            ax.text(v + 0.09, r + 0.5, text, va="center", ha="left", clip_on=False)
            printed.append([ds, name, mol, text, repr(v)])
    canvas.text(label_w + (3 * col_w + axis_w) / 2, 3.5,
                "Bits per letter (one shared axis for all four alphabets, 0 to log2(20) = 4.322)", ha="center")

    # "standard" keeps the page at exactly 183 x 64 mm; the style's default ("tight")
    # would crop or grow it to the drawn content.
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(folder / f"{STEM}.svg")
        fig.savefig(folder / f"{STEM}.pdf")
        fig.savefig(folder / f"{STEM}.png", dpi=600)
    pf.to_256_colours(folder / f"{STEM}.png")
    plt.close(fig)

    with (folder / "Figure1b_labels.tsv").open("w") as out:
        out.write("dataset\talphabet\tkmerseek_moltype\tprinted_label\tbits_per_letter\n")
        for row in printed:
            out.write("\t".join(row) + "\n")
    return printed


def write_render_inputs(folder: Path = HERE) -> None:
    """One amino_acid/count TSV per dataset, the input the v5 figure.py's panel b reads."""
    render = folder / "render"
    render.mkdir(exist_ok=True)
    rows: dict[str, list[tuple[str, str]]] = {}
    with (folder / "residue_counts.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows.setdefault(row["dataset"], []).append((row["amino_acid"], row["count"]))
    for ds in DATASETS:
        with (render / f"{ds}.tsv").open("w") as out:
            out.write("amino_acid\tcount\n")
            for aa, n in rows[ds]:
                out.write(f"{aa}\t{n}\n")


if __name__ == "__main__":
    write_render_inputs()
    for row in draw():
        print("\t".join(row))
