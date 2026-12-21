"""Draw Figure 1b: bits per letter of four kmerseek alphabets in five protein databases.

Reads bits_per_letter.tsv, alphabet_ranges.tsv and alphabets_v060.tsv (written by
entropy.py and extract_alphabets.py) and writes, in this folder:

    Figure1b_bits_per_letter_uniref_swissprot_human.svg   editable text (fonts not outlined)
    Figure1b_bits_per_letter_uniref_swissprot_human.pdf   vector, Arial embedded as TrueType
    Figure1b_bits_per_letter_uniref_swissprot_human.png   600 dpi, 256-colour palette
    Figure1b_labels.tsv                                   every printed value and its source
    render/<dataset>.tsv                                  amino_acid, count for the v5 figure.py

Top: the residue classes of each alphabet (the v5 class key, hydrophobic gold, polar blue).
Bottom: one panel per alphabet, one row per database. Each row is one dot on a thin grey
line: Swiss-Prot filled, the other four databases open grey circles. Each panel has its
own x scale, zoomed to its five values (Olga's design, PR 257 review, 2026-12-19; it
replaces the earlier shared 0 to 4.322 axis with bars from zero, on which the
differences between databases were too small to see). The value to three decimals sits
to the right of each row, and under each panel the spread: (highest - lowest) / the
Swiss-Prot value.

    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python3 -I panel_b.py
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "notebooks"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import pubfig as pf  # noqa: E402

STEM = "Figure1b_bits_per_letter_uniref_swissprot_human"
DATASETS = ["UniRef100", "UniRef90", "UniRef50", "Swiss-Prot", "Human"]
HIGHLIGHT = "Swiss-Prot"
# Display name, kmerseek moltype, what the classes are, x limits (clean values that hold
# all five databases; checked in draw()), tick label format.
ALPHABETS = [
    ("Protein20", "protein20", "Residue identity", (4.155, 4.180), "{:.3f}"),
    ("Dayhoff6", "dayhoff6", "Substitution groups", (2.235, 2.285), "{:.3f}"),
    ("H/P", "hp_lehninger2", "Hydrophobic vs. polar", (0.9965, 1.0005), "{:.4f}"),
    ("Cys2", "cys2", "Cysteine vs. other", (0.100, 0.160), "{:.3f}"),
]
GOLD, BLUE = "#f6b846", "#1672a0"  # hydrophobic, polar: the v5 class key
BOX_FILLS = ("#e5edf1", "#d0dee6")  # alternate class boxes, no meaning beyond "next class"
# One colour per meaning: vermillion (Okabe-Ito) means only "Swiss-Prot". Gold and blue
# mean hydrophobic and polar in the key; the alphabet colour swatches of the bar version
# are gone, because colour no longer marks the alphabet.
SWISSPROT_COLOUR = "#D55E00"
OTHER_EDGE = "#7a7a7a"
GUIDE = "#d9d9d9"
WIDTH_MM, HEIGHT_MM = pf.TWO_COLUMN_MM, 72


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


def read_spread(path: Path) -> dict[str, float]:
    with path.open() as handle:
        return {r["alphabet"]: float(r["spread_fraction_of_swissprot"])
                for r in csv.DictReader(handle, delimiter="\t")}


def spread_label(fraction: float) -> str:
    """Spread as a percentage: one decimal under 10%, whole numbers above."""
    pct = 100 * fraction
    return f"spread {pct:.1f}%" if pct < 10 else f"spread {pct:.0f}%"


def draw(folder: Path = HERE) -> list[list[str]]:
    bits, release = read_bits(folder / "bits_per_letter.tsv")
    classes = read_classes(folder / "alphabets_v060.tsv")
    spread = read_spread(folder / "alphabet_ranges.tsv")
    pf.use_style()
    fig = plt.figure(figsize=(WIDTH_MM * pf.MM, HEIGHT_MM * pf.MM))
    # One canvas in mm for text, the class key and the legend.
    canvas = mm_axes(fig, 0, 0, WIDTH_MM, HEIGHT_MM)
    canvas.set_xlim(0, WIDTH_MM)
    canvas.set_ylim(0, HEIGHT_MM)
    canvas.axis("off")

    canvas.text(1, HEIGHT_MM - 1, "b", fontsize=8, fontweight="bold", va="top")
    canvas.text(5, HEIGHT_MM - 1.2, "Amino acid alphabets and the information in one letter",
                fontweight="bold", va="top")

    # Class key: one row per alphabet.
    row_h, top = 4.6, HEIGHT_MM - 7.5
    letter_w, pad = 1.55, 1.3
    for i, (name, mol, what, _, _) in enumerate(ALPHABETS):
        y = top - i * row_h
        canvas.text(1, y, name, fontweight="bold", va="center")
        canvas.text(17, y, what, va="center")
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

    # Legend for the dots, above the panels.
    legend_y = top - 4 * row_h - 1.6
    lx = 27.0
    canvas.add_line(Line2D([lx + 1], [legend_y], marker="o", ms=4.5, color=SWISSPROT_COLOUR,
                           mec=SWISSPROT_COLOUR, lw=0))
    canvas.text(lx + 3, legend_y, "Swiss-Prot (proposed for the main figure)", va="center")
    lx2 = lx + 56
    canvas.add_line(Line2D([lx2 + 1], [legend_y], marker="o", ms=4.5, mfc="white",
                           mec=OTHER_EDGE, mew=0.7, lw=0))
    canvas.text(lx2 + 3, legend_y, "other databases", va="center")
    canvas.text(lx2 + 28, legend_y, "x axis: Shannon bits per letter", va="center")

    # Panels.
    rows_bottom, row_step = 16.0, 4.2
    rows_top = rows_bottom + row_step * len(DATASETS)
    label_w, col_w, axis_w = 27.0, 39.0, 24.0
    for r, ds in enumerate(DATASETS):
        y = rows_top - (r + 0.5) * row_step
        canvas.text(1, y, f"{ds} ({release[ds]})", va="center",
                    fontweight="bold" if ds == HIGHLIGHT else "normal")
    printed = []
    for c, (name, mol, _, (lo, hi), tick_fmt) in enumerate(ALPHABETS):
        values = [bits[ds, mol] for ds in DATASETS]
        if not (lo <= min(values) and max(values) <= hi):
            raise ValueError(f"{name}: limits {lo}-{hi} do not hold {values}")
        left = label_w + c * col_w
        ax = mm_axes(fig, left, rows_bottom, axis_w, rows_top - rows_bottom)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(DATASETS), 0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([lo, hi])
        ax.set_xticklabels([tick_fmt.format(lo), tick_fmt.format(hi)])
        ax.patch.set_alpha(0)
        canvas.text(left, rows_top + 2.6, name, fontweight="bold", va="center")
        for r, ds in enumerate(DATASETS):
            v = bits[ds, mol]
            y = r + 0.5
            ax.plot([lo, hi], [y, y], color=GUIDE, lw=0.5, zorder=1, solid_capstyle="butt")
            if ds == HIGHLIGHT:
                ax.plot([v], [y], "o", ms=4.5, color=SWISSPROT_COLOUR, zorder=3, clip_on=False)
            else:
                ax.plot([v], [y], "o", ms=4.5, mfc="white", mec=OTHER_EDGE, mew=0.7,
                        zorder=2, clip_on=False)
            text = label(v)
            canvas.text(left + axis_w + 1.5, rows_top - (r + 0.5) * row_step, text,
                        va="center", ha="left", gid=f"value-label-{ds}-{mol}",
                        fontweight="bold" if ds == HIGHLIGHT else "normal")
            printed.append([ds, name, mol, text, repr(v)])
        canvas.text(left, rows_bottom - 7.0, spread_label(spread[mol]), va="center",
                    gid=f"spread-{mol}")
    canvas.text(label_w, 3.0, "Each panel has its own scale. "
                "Spread = (highest \u2212 lowest) \u00f7 the Swiss-Prot value.", va="center")

    # "standard" keeps the page at exactly 183 x 72 mm; the style's default ("tight")
    # would crop or grow it to the drawn content.
    # A fixed hash salt and no dates make the SVG and PDF the same bytes on every build.
    with plt.rc_context({"savefig.bbox": "standard", "svg.hashsalt": "figure1b"}):
        fig.savefig(folder / f"{STEM}.svg", metadata={"Date": None})
        fig.savefig(folder / f"{STEM}.pdf", metadata={"CreationDate": None, "ModDate": None})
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
