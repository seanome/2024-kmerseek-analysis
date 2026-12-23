"""Draw SF3a: bits per letter of amino-acid alphabets in five protein databases.

UniRef50 (release 2026_04) is the reference database. Reads the committed tables in
docs/figure1b/ (written there by entropy.py and extract_alphabets.py) and writes:

    figures/sf3a_bits_per_letter.{pdf,png,svg}         four alphabets
    figures/sf3a_bits_per_letter_all24.{pdf,png,svg}   all 24 kmerseek v0.6.0 alphabets
    tables/sf3a_bits_per_letter.tsv                    every plotted value, all 24 alphabets

Bits per letter is Shannon entropy, -sum(p * log2 p) over the alphabet's letters, where p
is the share of all standard residues in the database that fall in that letter. The
layout follows docs/figure1b/panel_b.py at commit 7056544, with UniRef50 as the filled
black diamond and the spread taken over the UniRef50 value.

    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python -I scripts/plot_sf3a.py
"""

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pubfig as pf
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

SOURCE = ROOT / "docs" / "figure1b"
ALL_ALPHABETS_TSV = SOURCE / "bits_per_letter_all_alphabets.tsv"
LONG_TSV = SOURCE / "bits_per_letter.tsv"
CLASSES_TSV = SOURCE / "alphabets_v060.tsv"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

DATASETS = ["UniRef100", "UniRef90", "UniRef50", "Swiss-Prot", "Human"]
REFERENCE = "UniRef50"
# kmerseek name, display name, what the classes are, x limits (checked in draw), tick format.
MAIN = [
    ("protein20", "protein20", "Residue identity", (4.155, 4.180), "{:.3f}"),
    ("dayhoff6", "dayhoff6", "Substitution groups", (2.235, 2.285), "{:.3f}"),
    ("hp_lehninger2", "HP", "Hydrophobic vs. polar; HP = hp_lehninger2", (0.9965, 1.0005),
     "{:.4f}"),
    ("cys2", "cys2", "Cysteine vs. other", (0.100, 0.160), "{:.3f}"),
]
# Shared colours (docs/figure1/figure.py at fe176b4): hydrophobic gold, polar blue.
# fe176b4 is on branch olgabot/fig1a-ced9-bcl2-v15, not on main.
HYDROPHOBIC, POLAR = "#E69F00", "#56B4E9"
BOX_FILLS = ("#e5edf1", "#d0dee6")  # alternate class boxes, no meaning beyond "next class"
REFERENCE_COLOUR = "black"  # filled diamond: UniRef50
OTHER_EDGE = "#7a7a7a"  # open grey circle: the other four databases
GUIDE = "#d9d9d9"
MARKER_SIZE = 4.5
WIDTH_MM = pf.TWO_COLUMN_MM


def read_all_alphabets(path: Path = ALL_ALPHABETS_TSV):
    """Unrounded bits per letter: {(dataset, alphabet): bits}, releases, class counts, order."""
    bits, release, n_classes, order = {}, {}, {}, []
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = {}
        for col in reader.fieldnames:
            if col.startswith("bits_"):
                name, rel = col[len("bits_"):].rsplit(" (", 1)
                columns[name] = col
                release[name] = rel.rstrip(")")
        if sorted(columns) != sorted(DATASETS):
            raise ValueError(f"unexpected databases in {path}: {sorted(columns)}")
        for row in reader:
            order.append(row["alphabet"])
            n_classes[row["alphabet"]] = int(row["n_classes"])
            for ds in DATASETS:
                bits[ds, row["alphabet"]] = float(row[columns[ds]])
    return bits, release, n_classes, order


def check_against_long_table(bits, path: Path = LONG_TSV) -> None:
    """The wide and long tables in docs/figure1b/ must agree to the last digit."""
    seen = 0
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if bits[row["dataset"], row["alphabet"]] != float(row["bits_per_letter"]):
                raise ValueError(f"{row['dataset']} {row['alphabet']}: tables disagree")
            seen += 1
    if seen != len(bits):
        raise ValueError(f"{path} has {seen} rows, wide table has {len(bits)}")


def read_classes(path: Path = CLASSES_TSV) -> dict[str, list[str]]:
    classes: dict[str, list[str]] = {}
    with path.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            classes.setdefault(row["alphabet"], []).append(row["residues"])
    return classes


def spread(bits, alphabet: str) -> dict:
    """(highest - lowest) / the UniRef50 value, from unrounded values."""
    values = {ds: bits[ds, alphabet] for ds in DATASETS}
    lo_ds = min(values, key=values.get)
    hi_ds = max(values, key=values.get)
    fraction = (values[hi_ds] - values[lo_ds]) / values[REFERENCE]
    return {"fraction": fraction, "lowest": lo_ds, "highest": hi_ds}


def spread_label(fraction: float) -> str:
    """One decimal under 10%, whole numbers above (as panel_b.py)."""
    pct = 100 * fraction
    return f"spread {pct:.1f}%" if pct < 10 else f"spread {pct:.0f}%"


def auto_limits(values: list[float]) -> tuple[tuple[float, float], str]:
    """Round limits that hold all values with a margin, and a tick format that tells them apart."""
    lo, hi = min(values), max(values)
    span = hi - lo
    decimals = max(3, math.ceil(-math.log10(span)) + 1) if span > 0 else 3
    step = 10 ** -decimals
    pad = max(span * 0.15, step)
    lo_lim = math.floor((lo - pad) / step) * step
    hi_lim = math.ceil((hi + pad) / step) * step
    return (round(lo_lim, decimals), round(hi_lim, decimals)), f"{{:.{decimals}f}}"


class Page:
    """A figure with one millimetre canvas for text, and axes placed in millimetres."""

    def __init__(self, height_mm: float):
        self.h = height_mm
        self.fig = plt.figure(figsize=(WIDTH_MM * pf.MM, height_mm * pf.MM))
        self.canvas = self.axes(0, 0, WIDTH_MM, height_mm)
        self.canvas.set_xlim(0, WIDTH_MM)
        self.canvas.set_ylim(0, height_mm)
        self.canvas.axis("off")

    def axes(self, left, bottom, width, height):
        return self.fig.add_axes([left / WIDTH_MM, bottom / self.h, width / WIDTH_MM,
                                  height / self.h])

    def text(self, x, y, s, **kw):
        return self.canvas.text(x, y, s, **kw)

    def save(self, stem: Path) -> None:
        # "standard" keeps the page at its set size; "tight" would crop or grow it.
        with plt.rc_context({"savefig.bbox": "standard", "svg.hashsalt": stem.name}):
            for ext, date in (("svg", "Date"), ("pdf", "CreationDate")):
                self.fig.savefig(stem.with_suffix(f".{ext}"), metadata={date: None})
            self.fig.savefig(stem.with_suffix(".png"), dpi=600)
        pf.to_256_colours(stem.with_suffix(".png"))
        plt.close(self.fig)


def dot_legend(page: Page, x: float, y: float) -> None:
    page.canvas.add_line(Line2D([x + 1], [y], marker="D", ms=MARKER_SIZE * 0.85,
                                color=REFERENCE_COLOUR, lw=0))
    page.text(x + 3, y, f"{REFERENCE} (reference), filled diamond", va="center")
    x2 = x + 54
    page.canvas.add_line(Line2D([x2 + 1], [y], marker="o", ms=MARKER_SIZE, mfc="white",
                                mec=OTHER_EDGE, mew=0.7, lw=0))
    page.text(x2 + 3, y, "other databases, open circle", va="center")


def dot_panel(page: Page, bits, alphabet, name, limits, tick_fmt, left, bottom, axis_w,
              row_step, show_values=True, name_size=None) -> list[str]:
    """One alphabet: a row per database, its dot on a thin guide, two end ticks."""
    lo, hi = limits
    values = [bits[ds, alphabet] for ds in DATASETS]
    if not (lo <= min(values) and max(values) <= hi):
        raise ValueError(f"{alphabet}: limits {lo}-{hi} do not hold {values}")
    top = bottom + row_step * len(DATASETS)
    ax = page.axes(left, bottom, axis_w, top - bottom)
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(DATASETS), 0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([lo, hi])
    ax.set_xticklabels([tick_fmt.format(lo), tick_fmt.format(hi)])
    ax.patch.set_alpha(0)
    page.text(left, top + 2.4, name, fontweight="bold", va="center",
              **({"fontsize": name_size} if name_size else {}))
    printed = []
    for r, ds in enumerate(DATASETS):
        v = bits[ds, alphabet]
        y = r + 0.5
        ax.plot([lo, hi], [y, y], color=GUIDE, lw=0.5, zorder=1, solid_capstyle="butt")
        if ds == REFERENCE:
            ax.plot([v], [y], "D", ms=MARKER_SIZE * 0.85, color=REFERENCE_COLOUR, zorder=3,
                    clip_on=False)
        else:
            ax.plot([v], [y], "o", ms=MARKER_SIZE, mfc="white", mec=OTHER_EDGE, mew=0.7,
                    zorder=2, clip_on=False)
        text = f"{v:.3f}"
        if show_values:
            page.text(left + axis_w + 1.5, top - (r + 0.5) * row_step, text, va="center",
                      ha="left", fontweight="bold" if ds == REFERENCE else "normal")
        printed.append(text)
    return printed


def database_labels(page: Page, release, bottom, row_step, x=1.0) -> None:
    top = bottom + row_step * len(DATASETS)
    for r, ds in enumerate(DATASETS):
        page.text(x, top - (r + 0.5) * row_step, f"{ds} ({release[ds]})", va="center",
                  fontweight="bold" if ds == REFERENCE else "normal")


def draw_main(bits, release, classes) -> dict:
    """SF3a: four alphabets, with the class key on top."""
    page = Page(74)
    page.text(1, page.h - 1, "a", fontsize=8, fontweight="bold", va="top")
    page.text(5, page.h - 1.2, "Amino acid alphabets and the information in one letter",
              fontweight="bold", va="top")

    # Class key: one row per alphabet.
    row_h, top = 4.6, page.h - 7.5
    letter_w, pad = 1.55, 1.3
    for i, (mol, name, what, _, _) in enumerate(MAIN):
        y = top - i * row_h
        page.text(1, y, name, fontweight="bold", va="center")
        page.text(17, y, what, va="center")
        x = 70
        for j, group in enumerate(classes[mol]):
            w = len(group) * letter_w + pad
            if mol == "hp_lehninger2":
                fill = HYDROPHOBIC if j == 0 else POLAR
            else:
                fill = BOX_FILLS[j % 2]
            page.canvas.add_patch(Rectangle((x, y - 1.75), w, 3.5, color=fill, lw=0))
            page.text(x + w / 2, y, group, family="monospace", fontweight="bold",
                      ha="center", va="center", color="black")
            x += w + 0.4
        if mol == "hp_lehninger2":
            page.text(x + 1.5, y, "gold = hydrophobic, blue = polar", va="center")

    # Legend for the dots, above the panels.
    legend_y = top - 4 * row_h - 1.6
    dot_legend(page, 27.0, legend_y)

    # Panels.
    rows_bottom, row_step = 19.0, 4.2
    label_w, col_w, axis_w = 27.0, 39.0, 24.0
    database_labels(page, release, rows_bottom, row_step)
    printed = {}
    for c, (mol, name, _, limits, tick_fmt) in enumerate(MAIN):
        left = label_w + c * col_w
        printed[mol] = dot_panel(page, bits, mol, name, limits, tick_fmt, left, rows_bottom,
                                 axis_w, row_step)
        page.text(left, 7.5, spread_label(spread(bits, mol)["fraction"]), va="center")
    span_right = label_w + 3 * col_w + axis_w
    page.text((label_w + span_right) / 2, 12.5, "Shannon bits per letter", ha="center",
              va="center", fontsize=7)
    page.text(label_w, 3.0, "Each panel has its own scale. "
              "Spread = (highest − lowest) ÷ the UniRef50 value.", va="center")
    page.save(FIGURES / "sf3a_bits_per_letter")
    return printed


def draw_all24(bits, release, n_classes, order) -> dict:
    """All 24 alphabets in the same dot design, 5 per row (fits 170 mm tall), fewest letters first."""
    alphabets = sorted(order, key=lambda a: (a == "protein20", n_classes[a], a))
    ncol = 5
    nrow = math.ceil(len(alphabets) / ncol)
    row_step, block = 3.4, 29.0  # 12 + 5 x 29 + 9 = 166 mm, under the 170 mm limit
    head, foot = 12.0, 9.0
    page = Page(head + nrow * block + foot)
    if page.h > pf.MAX_HEIGHT_MM:
        raise SystemExit(f"STOP: all-24 figure is {page.h:.1f} mm tall, limit {pf.MAX_HEIGHT_MM}")
    page.text(1, page.h - 1, "a", fontsize=8, fontweight="bold", va="top")
    page.text(5, page.h - 1.2, "Information in one letter, all 24 kmerseek v0.6.0 alphabets,"
              " fewest letters first (residue classes: SF1a)", fontweight="bold", va="top")
    dot_legend(page, 27.0, page.h - 7.5)
    label_w, col_w, axis_w = 27.0, 31.0, 19.0
    printed = {}
    for i, mol in enumerate(alphabets):
        r, c = divmod(i, ncol)
        bottom = page.h - head - (r + 1) * block + 9.5
        if c == 0:
            database_labels(page, release, bottom, row_step)
        left = label_w + c * col_w
        if mol in {m for m, *_ in MAIN}:
            limits, fmt = next((lim, f) for m, _, _, lim, f in MAIN if m == mol)
        else:
            limits, fmt = auto_limits([bits[ds, mol] for ds in DATASETS])
        name = mol  # panels run from fewest letters to most
        printed[mol] = dot_panel(page, bits, mol, name, limits, fmt, left, bottom, axis_w,
                                 row_step, name_size=6)  # 6 pt: five long names fit side by side
        page.text(left, bottom - 6.0, spread_label(spread(bits, mol)["fraction"]),
                  va="center")
    span_right = label_w + (ncol - 1) * col_w + axis_w
    page.text((label_w + span_right) / 2, 5.5, "Shannon bits per letter", ha="center",
              va="center", fontsize=7)
    page.text(label_w, 1.8, "Each panel has its own scale. "
              "Spread = (highest − lowest) ÷ the UniRef50 value.", va="center")
    page.save(FIGURES / "sf3a_bits_per_letter_all24")
    return printed


def write_table(bits, release, n_classes, order, printed_main, printed_all) -> None:
    main = {m for m, *_ in MAIN}
    with (TABLES / "sf3a_bits_per_letter.tsv").open("w") as out:
        out.write("alphabet\tn_classes\tdatabase\trelease\tis_reference\tbits_per_letter\t"
                  "printed_label\tspread_fraction_of_uniref50\tspread_percent\t"
                  "lowest_database\thighest_database\tin_four_alphabet_figure\tsource\n")
        for mol in order:
            s = spread(bits, mol)
            for r, ds in enumerate(DATASETS):
                out.write("\t".join([
                    mol, str(n_classes[mol]), ds, release[ds],
                    "yes" if ds == REFERENCE else "no", repr(bits[ds, mol]),
                    printed_all[mol][r], repr(s["fraction"]), f"{100 * s['fraction']:.4f}",
                    s["lowest"], s["highest"], "yes" if mol in main else "no",
                    "docs/figure1b/bits_per_letter_all_alphabets.tsv",
                ]) + "\n")
                if mol in main and printed_main[mol][r] != printed_all[mol][r]:
                    raise ValueError(f"{mol} {ds}: the two figures print different values")


def main() -> None:
    bits, release, n_classes, order = read_all_alphabets()
    check_against_long_table(bits)
    if len(order) != 24:
        raise ValueError(f"expected 24 alphabets, found {len(order)}")
    classes = read_classes()
    pf.use_style()
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    printed_main = draw_main(bits, release, classes)
    printed_all = draw_all24(bits, release, n_classes, order)
    write_table(bits, release, n_classes, order, printed_main, printed_all)
    for mol, *_ in MAIN:
        s = spread(bits, mol)
        print(f"{mol}\tspread / UniRef50 = {100 * s['fraction']:.4f}%"
              f"\t({s['lowest']} to {s['highest']})")


if __name__ == "__main__":
    main()
