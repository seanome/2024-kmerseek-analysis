#!/usr/bin/env python3
"""The k-mer sizes to test, in bits per k-mer: panel e of Supplementary Fig. 1.

Bits per k-mer is k times the bits one letter carries, H, the Shannon entropy of the
alphabet's class shares in UniRef50 2026_04. It treats letters as independent.

    python scripts/plot_suppfig1_bits_range.py     writes tables/suppfig1_tested_k_in_bits.tsv

draw_bits() draws the panel. It shares the 24 rows of panels a, c and d, so
scripts/plot_suppfig1_24.py --sf1 calls it and saves all four as one drawing. Each mark has an
id in the SVG, which tests/test_suppfig_legends.py uses to compare it with the table.
"""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parent.parent
COUNTS = REPO / "results/kmer_occupancy/residue_counts_uniref50.tsv"
CLASSES = REPO / "tables/suppfig1_24_values.csv"
KSIZES = REPO / "tables/ksizes_to_test_24_alphabets.tsv"
BITS_3 = REPO / "docs/figure1/bits_per_letter_wide.tsv"
BITS_24 = REPO / "tables/sf3a_bits_per_letter.tsv"
OUT = REPO / "tables/suppfig1_tested_k_in_bits.tsv"
N_RESIDUES = 12_724_096_345  # standard residues in UniRef50 2026_04
REF_K = 7  # the dashed line: the bits of a protein20 k-mer of this size
MARKED = ("protein20", "dayhoff6", "hp_lehninger2")  # the three alphabets of Fig. 1c
FIG1A = "hp_lehninger2"  # Fig. 1a's alphabet; its k is this alphabet's smallest
X_MAX = 38


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP: " + msg)


def tested_k_in_bits() -> pl.DataFrame:
    """One row per alphabet: H, the range of k to test, both ends in bits, and the first
    whole k that reaches the dashed line."""
    counts = dict(pl.read_csv(COUNTS, separator="\t").iter_rows())
    total = sum(counts.values())
    check(total == N_RESIDUES, f"UniRef50 has {total:,} residues, not {N_RESIDUES:,}")
    entropy = {}
    for name, classes in pl.read_csv(CLASSES).select("alphabet", "classes").iter_rows():
        check(sorted(classes.replace(" ", "")) == sorted(counts), f"{name}: classes")
        shares = [sum(counts[r] for r in c) / total for c in classes.split()]
        entropy[name] = -sum(p * math.log2(p) for p in shares)
    # the same bits as Figure 1's table (three alphabets) and Supplementary Fig. 3a's (24)
    wide = {
        r["kmerseek_moltype"]: r for r in pl.read_csv(BITS_3, separator="\t").to_dicts()
    }
    for name, value in zip(MARKED, (4.17428, 2.25625, 0.99946)):
        [column] = [c for c in wide[name] if c.startswith("UniRef50 (")]  # its release
        saved = float(wide[name][column])
        check(
            abs(entropy[name] - saved) < 1e-6 and abs(saved - value) < 1e-5,
            f"{name}: {entropy[name]} bits, saved {saved}",
        )
    other = dict(
        pl.read_csv(BITS_24, separator="\t")
        .filter(pl.col("database") == "UniRef50")
        .select("alphabet", "bits_per_letter")
        .iter_rows()
    )
    for name, h in entropy.items():
        check(abs(h - other[name]) < 1e-6, f"{name}: {h} bits, {other[name]} in sf3a")
    target = REF_K * entropy["protein20"]
    check(f"{target:.2f}" == "29.22", f"the dashed line is at {target:.2f} bits")
    k = pl.read_csv(KSIZES, separator="\t")
    check(set(k["alphabet"]) == set(entropy) and k.height == 24, "alphabets differ")
    h = pl.col("alphabet").replace_strict(entropy, return_dtype=pl.Float64)
    table = k.select(
        "alphabet",
        "n_letters",
        h.alias("H_uniref50"),
        "k_min",
        "k_max",
        (pl.col("k_min") * h).alias("bits_at_k_min"),
        (pl.col("k_max") * h).alias("bits_at_k_max"),
        # rounded first, so that protein20's 7 x H / H stays 7
        (target / h).round(9).ceil().cast(pl.Int64).alias("k_reaching_ref"),
    )
    reach = dict(table.select("alphabet", "k_reaching_ref").iter_rows())
    check([reach[a] for a in MARKED] == [7, 13, 30], f"first k: {reach}")
    return table


def key_entries(band, table: pl.DataFrame, uniref50: str) -> list:
    """The panel's key, in the form plot_suppfig1_24.draw() reads: (mark, text)."""
    h = dict(table.select("alphabet", "H_uniref50").iter_rows())
    k_a = dict(table.select("alphabet", "k_min").iter_rows())[FIG1A]
    return [
        (band, "<k>-mer sizes to test; numbers are <k>"),
        (DASHED, f"{REF_K * h['protein20']:.2f} bits: a {REF_K}-letter protein20 <k>-mer"),
        (DIAMOND, "first <k> to reach the dashed line, drawn for the alphabets of Fig. 1c"),
        (SQUARE, f"<k> = {k_a}, the <k>-mer size in Fig. 1a"),
        ({**DOTTED, "color": uniref50}, f"{math.log2(N_RESIDUES):.2f} bits: log2 of UniRef50's residues"),
    ]  # fmt: skip


DASHED = {"color": "black", "lw": 0.7, "ls": (0, (3, 1.6))}
DOTTED = {"lw": 1.0, "ls": (0, (1, 1.2))}  # in UniRef50's colour, whose size it shows
DIAMOND = {"marker": "D", "ms": 2.8, "mfc": "white", "mec": "black", "mew": 0.6}
SQUARE = {"marker": "s", "ms": 5.0, "mfc": "none", "mec": "black", "mew": 0.6}


def draw_bits(
    ax, ys, names, band: str, human: str, uniref50: str, guide: str, circle: dict
) -> pl.DataFrame:
    """Per alphabet, a grey bar from the smallest to the largest k to test, in bits."""
    table = tested_k_in_bits()
    by = {r["alphabet"]: r for r in table.to_dicts()}
    dashed, dotted = REF_K * by["protein20"]["H_uniref50"], math.log2(N_RESIDUES)
    ax.set_xlim(0, X_MAX)  # before the numbers, which are measured below
    ax.axvline(dashed, zorder=0.8, gid="bits-dashed", **DASHED)
    ax.axvline(dotted, color=uniref50, zorder=0.8, gid="bits-dotted", **DOTTED)

    def label(k, x, y, where, gid):
        # on white: the numbers above two diamonds sit on the dashed line
        dx, dy, ha, va = {
            "left": (-2.6, 0, "right", "center_baseline"),
            "right": (2.6, 0, "left", "center_baseline"),
            "above": (0, 3.8, "center", "bottom"),
            "above left": (1.4, 3.8, "right", "bottom"),
        }[where]
        return ax.annotate(str(k), (x, y), xytext=(dx, dy), textcoords="offset points",
                           ha=ha, va=va, fontsize=5, zorder=3.5, gid=gid,
                           bbox={"fc": "white", "lw": 0, "pad": 0.3})  # fmt: skip

    def on_a_line(text):
        at = text.get_window_extent()
        xs = (ax.transData.transform((v, 0))[0] for v in (dashed, dotted))
        return any(at.x0 - 1 < x < at.x1 + 1 for x in xs)

    for name, y in zip(names, ys):
        r = by[name]
        lo, hi = r["bits_at_k_min"], r["bits_at_k_max"]
        ax.axhline(y, color=guide, lw=0.3, zorder=0)
        ax.add_patch(
            Rectangle((lo, y - 1.2), hi - lo, 2.4, facecolor=band, lw=0, zorder=0.5,
                      gid=f"bits-bar-{name}")
        )  # fmt: skip
        ax.plot(lo, y, "o", mfc="white", mec=human, zorder=2, **circle,
                gid=f"bits-open-{name}")  # fmt: skip
        ax.plot(hi, y, "o", mfc=uniref50, mec=uniref50, zorder=3, **circle,
                gid=f"bits-filled-{name}")  # fmt: skip
        square = name == FIG1A
        if square:
            ax.plot(lo, y, zorder=4, ls="", gid=f"bits-square-{name}", **SQUARE)
        ax.annotate(str(r["k_min"]), (lo, y), xytext=(-3.8 if square else -2.6, 0),
                    textcoords="offset points", ha="right", va="center_baseline", fontsize=5,
                    gid=f"bits-k-open-{name}")  # fmt: skip
        x_ref = r["k_reaching_ref"] * r["H_uniref50"]
        past = name in MARKED and x_ref > hi  # its diamond is where the label would go
        # a number on one of the lines would say that this k reaches it
        places = ("above", "above left") if past else ("right", "above", "above left")
        for where in places:
            text = label(r["k_max"], hi, y, where, f"bits-k-filled-{name}")
            if not on_a_line(text):
                break
            text.remove()
        else:
            check(False, f"no place for the k = {r['k_max']} of {name}")
        if name in MARKED:
            ax.plot(x_ref, y, zorder=4, ls="", gid=f"bits-diamond-{name}", **DIAMOND)
            label(r["k_reaching_ref"], x_ref, y, "right" if past else "above",
                  f"bits-k-diamond-{name}")  # fmt: skip
    check(table["bits_at_k_max"].max() < X_MAX - 2, "a bar runs off the axis")
    shortest = (table["bits_at_k_max"] - table["bits_at_k_min"]).min()
    points = ax.transData.transform([(0, 0), (shortest, 0)])[:, 0] * 72 / ax.figure.dpi
    wide = circle["ms"] + circle["mew"]
    check(points[1] - points[0] >= wide, "two circles overlap in panel e")
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Bits per $\\mathit{k}$-mer")
    return table


if __name__ == "__main__":
    tested_k_in_bits().write_csv(OUT, separator="\t")
    print(f"wrote {OUT.relative_to(REPO)}")
