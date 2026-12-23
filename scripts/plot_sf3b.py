"""Draw SF3b: the k-mer length at which each alphabet carries as many bits as 7 protein20 letters.

Reads the unrounded UniRef50 (2026_04) bits per letter from
docs/figure1b/bits_per_letter_all_alphabets.tsv and writes:

    figures/sf3b_kmer_length.{pdf,png,svg}
    tables/sf3b_kmer_length.tsv

A k-mer of independent letters carries k x (bits per letter) bits, so each alphabet is a
straight line from the origin. The reference is 7 x (protein20 bits per letter in
UniRef50), and k_equal = reference / (the alphabet's bits per letter). This redraws
"panel c" of docs/figure1/figure.py (commit fe176b4, on branch
olgabot/fig1a-ced9-bcl2-v15) in matplotlib with UniRef50 in place
of Swiss-Prot. No seed length (k*) is changed or drawn.

    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python -I scripts/plot_sf3b.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pubfig as pf
from matplotlib.lines import Line2D
from plot_sf3a import check_against_long_table, read_all_alphabets

DATABASE = "UniRef50"
REFERENCE_LETTERS = 7
# kmerseek name, display name, colour (docs/figure1/figure.py at fe176b4), printed decimals.
# fe176b4 is on branch olgabot/fig1a-ced9-bcl2-v15, not on main.
# Decimals: enough that (printed reference) / (printed bits) rounds to the printed k.
ALPHABETS = [
    ("protein20", "protein20", "#152d40", 3),
    ("dayhoff6", "dayhoff6", "#009E73", 3),
    ("hp_lehninger2", "HP", "#CC79A7", 3),
    ("cys2", "cys2", "#D55E00", 4),
]
REFERENCE_DECIMALS = 3
REFERENCE_LINE = "#8c9ba5"
X_MAX, Y_MAX = 32, 40
WIDTH_MM, HEIGHT_MM = pf.ONE_COLUMN_MM, 84
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def first_whole_k(x: float) -> int:
    """The smallest whole k with k * bits >= the reference: the first k that reaches the line.

    Rounded to 9 decimals first so that protein20's 7.000000000000001 stays 7. Panel h of the
    older figures/SuppFig1.pdf and Figure 1c use the same rule (HP 30, not the nearest 29, which falls short).
    """
    return math.ceil(round(x, 9))


def compute(bits) -> tuple[float, list[dict]]:
    reference = REFERENCE_LETTERS * bits[DATABASE, "protein20"]
    printed_reference = float(f"{reference:.{REFERENCE_DECIMALS}f}")
    rows = []
    for mol, name, colour, decimals in ALPHABETS:
        b = bits[DATABASE, mol]
        k_equal = reference / b
        k = first_whole_k(k_equal)
        printed_bits = f"{b:.{decimals}f}"
        division = printed_reference / float(printed_bits)
        if first_whole_k(round(division, 2)) != k:  # printed values carry 2-4 decimals
            raise ValueError(f"{mol}: {printed_reference} / {printed_bits} = {division}, not {k}")
        rows.append({"alphabet": mol, "name": name, "colour": colour, "bits": b,
                     "k_equal": k_equal, "k": k, "printed_bits": printed_bits,
                     "division": division})
    if abs(rows[0]["k_equal"] - REFERENCE_LETTERS) > 1e-9:
        raise ValueError(f"protein20 k_equal is {rows[0]['k_equal']}, not 7")
    return reference, rows


def draw(reference: float, rows: list[dict]) -> None:
    pf.use_style()
    fig = plt.figure(figsize=(WIDTH_MM * pf.MM, HEIGHT_MM * pf.MM))

    def mm(x, y):  # figure fraction from millimetres
        return x / WIDTH_MM, y / HEIGHT_MM

    fig.text(*mm(1, HEIGHT_MM - 1), "b", fontsize=8, fontweight="bold", va="top")
    fig.text(*mm(5, HEIGHT_MM - 1.2), "k-mer length that matches 7 amino acid letters",
             fontweight="bold", va="top")
    fig.text(*mm(5, HEIGHT_MM - 5.4),
             "Independent draws from UniRef50 (2026_04) residue frequencies", va="top",
             fontsize=6)

    # Legend, before the plot in reading order.
    top = HEIGHT_MM - 12.5
    step = 3.4
    fig.text(*mm(5, top), "Alphabet (bits per letter)", va="center", fontsize=6,
             fontweight="bold")
    for i, r in enumerate(rows):
        y = top - (i + 1) * step
        fig.add_artist(Line2D([5 / WIDTH_MM, 10 / WIDTH_MM], [y / HEIGHT_MM] * 2,
                              color=r["colour"], lw=1.0))
        fig.text(*mm(11.5, y), f"{r['name']} ({r['printed_bits']})", va="center",
                 fontsize=6)
    x2 = 41
    fig.add_artist(Line2D([x2 / WIDTH_MM, (x2 + 5) / WIDTH_MM], [(top - step) / HEIGHT_MM] * 2,
                          color=REFERENCE_LINE, lw=1.0, ls=(0, (3.5, 2.5))))
    fig.text(*mm(x2 + 6.5, top - step), "7 protein20 letters", va="center", fontsize=6)
    fig.add_artist(Line2D([(x2 + 2.5) / WIDTH_MM], [(top - 2 * step) / HEIGHT_MM],
                          marker="o", ms=3.5, color="#4d4d4d", lw=0))
    fig.text(*mm(x2 + 6.5, top - 2 * step), "first whole k that reaches", va="center",
             fontsize=6)
    fig.text(*mm(x2 + 6.5, top - 3 * step), "7 letters; number = that k", va="center",
             fontsize=6)
    fig.text(*mm(x2, top - 4 * step), "HP = hp_lehninger2", va="center", fontsize=6)

    # Plot.
    left, bottom, right = 12.0, 10.0, 15.0
    plot_top = top - 4 * step - 4.5
    ax = fig.add_axes([left / WIDTH_MM, bottom / HEIGHT_MM,
                       (WIDTH_MM - left - right) / WIDTH_MM, (plot_top - bottom) / HEIGHT_MM])
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, Y_MAX)
    ax.set_xticks(range(0, X_MAX + 1, 8))
    ax.set_yticks(range(0, Y_MAX + 1, 10))
    ax.set_xlabel("k-mer length (residues)")
    ax.set_ylabel("Mean bits per k-mer")
    ax.axhline(reference, color=REFERENCE_LINE, lw=1.0, ls=(0, (3.5, 2.5)), zorder=1)
    ax.text(X_MAX + 0.6, reference, f"{reference:.{REFERENCE_DECIMALS}f} bits", va="center",
            ha="left", fontsize=6, clip_on=False)
    for r in rows:
        x_end = min(X_MAX, Y_MAX / r["bits"])
        ax.plot([0, x_end], [0, x_end * r["bits"]], color=r["colour"], lw=1.0, zorder=2,
                solid_capstyle="butt")
        if r["k_equal"] <= X_MAX:
            ax.plot([r["k"]], [r["k"] * r["bits"]], "o", ms=3.5, color=r["colour"], zorder=3,
                    mec="white", mew=0.4)
            ax.text(r["k"] - 0.7, r["k"] * r["bits"] + 1.2, str(r["k"]), ha="right",
                    va="bottom", fontsize=6)
        else:
            ax.annotate(f"{r['name']} k = {r['k']}", xy=(X_MAX, 6.5), xytext=(X_MAX - 4.2, 6.5),
                        ha="right", va="center", fontsize=6,
                        arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "black",
                                    "shrinkA": 1, "shrinkB": 0})

    stem = FIGURES / "sf3b_kmer_length"
    with plt.rc_context({"savefig.bbox": "standard", "svg.hashsalt": stem.name}):
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        fig.savefig(stem.with_suffix(".png"), dpi=600)
    pf.to_256_colours(stem.with_suffix(".png"))
    plt.close(fig)


def write_table(reference: float, rows: list[dict], release: str) -> None:
    printed_reference = f"{reference:.{REFERENCE_DECIMALS}f}"
    with (TABLES / "sf3b_kmer_length.tsv").open("w") as out:
        out.write("alphabet\tdisplay_name\tdatabase\trelease\tbits_per_letter\treference_bits\t"
                  "k_equal\tk_first\tprinted_bits\tprinted_reference\t"
                  "printed_reference_over_printed_bits\tsource\n")
        for r in rows:
            out.write("\t".join([
                r["alphabet"], r["name"], DATABASE, release, repr(r["bits"]), repr(reference),
                repr(r["k_equal"]), str(r["k"]), r["printed_bits"], printed_reference,
                f"{r['division']:.4f}", "docs/figure1b/bits_per_letter_all_alphabets.tsv",
            ]) + "\n")


def main() -> None:
    bits, release, _, _ = read_all_alphabets()
    check_against_long_table(bits)
    reference, rows = compute(bits)
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    draw(reference, rows)
    write_table(reference, rows, release[DATABASE])
    print(f"reference = 7 x protein20 = {reference!r} (printed {reference:.3f})")
    for r in rows:
        print(f"{r['alphabet']}\tbits {r['bits']!r}\tk_equal {r['k_equal']:.2f}\tk {r['k']}"
              f"\tprinted {reference:.3f} / {r['printed_bits']} = {r['division']:.4f}")


if __name__ == "__main__":
    main()
