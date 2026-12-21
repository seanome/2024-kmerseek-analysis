#!/usr/bin/env python3
"""Supplementary Fig. 1 g-i: the old Figure 1 panels b-d, moved here (PR 248).

Olga chose to move them as they were (2026-12-20). The drawing code is a matplotlib port
of docs/figure1/panel_b.py and figure.py at 2024-kmerseek-analysis commit c14d78f6
(PR 255, branch codex/figure1-v12-history), with the fixes from that PR's code review:

* g: bits per letter by Shannon entropy, H = -sum(p log2 p), for four alphabets, from
  three residue frequency sources. The UniRef and BFD columns, which had no counts, are
  left out, and a missing input stops the script instead of falling back.
* h: bits per k-mer, k x H, against k. A point marks the first whole k that reaches the
  29.18 bits of a seven-residue protein20 k-mer.
* i: E-value calibration, observed / expected false hits. Left: median over 22 SCOPe40
  settings, kmerseek v0.5.0 (PR 232). Right: shuffled decoys, kmerseek v0.6 exact search.

Panels b-c of the same figure use collision information, -log2(sum p^2), which gives
fewer bits than Shannon entropy when one class dominates (cys2: 0.040 against 0.106).

Inputs, all in tables/:
  swissprot_2026_03_residue_counts.csv   Swiss-Prot 2026_03, 209,008,777 residues
  suppfig1_human_aa_kosmrlj2008.tsv      human residues per 10,000, Kosmrlj et al. 2008,
                                         PNAS, Table S1 (copied from c14d78f6 panel_b.py)
  suppfig1_scope40_evalue_check_v050.tsv c14d78f6 docs/figure1/check.tsv (PR 232 subset)
  suppfig1_run_step_decoys_v060.tsv      c14d78f6 docs/figure1/decoys.tsv, from
                                         seanome/kmerseek defb2b07
                                         scripts/plot_run_evalue_step_decoys.py
Writes figures/suppfig1_24_alphabets_ghi.{pdf,svg,png} and tables/suppfig1_ghi_values.csv.

    python scripts/plot_suppfig1_ghi.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")  # same size on every machine (see plot_suppfig1_24.py)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402

check = s1.check
T = REPO / "tables"
STEM = REPO / "figures/suppfig1_24_alphabets_ghi"
VALUES = T / "suppfig1_ghi_values.csv"
TICKS = ["Swiss-Prot\n2026_03", "Human\nKošmrlj 2008", "Uniform\n5% each"]

# Figure 1 colours (PR 255), one per alphabet
INK = "#152d40"
ALPHABETS = [  # name, classes, colour, what it keeps
    ("protein20", list("ACDEFGHIKLMNPQRSTVWY"), INK, "amino acids"),
    (
        "dayhoff6",
        ["C", "AGPST", "DENQ", "HKR", "ILMV", "FWY"],
        "#009E73",
        "substitution groups",
    ),
    ("hp_lehninger2", ["AFGILMPVWY", "CDEHKNQRST"], "#CC79A7", "hydrophobic or polar"),
    ("cys2", ["C", "ADEFGHIKLMNPQRSTVWY"], "#0072B2", "cysteine or not"),
]
HYD, POL = "#E69F00", "#56B4E9"  # hydrophobic and polar classes
BOX = [
    "#e5edf1",
    "#d0dee6",
]  # other classes: alternating greys only separate neighbours
RUN_INK, KA_INK = "#5a5a5a", "#b0b0b0"
REF_K = 7  # protein20 reference length, residues
CUTOFFS = [0.01, 0.1, 1.0, 10.0, 100.0]
N_QUERIES = 5713
N_SETTINGS = 22
DECOY_EXPECTED = 240  # 25 queries x (480/500) decoys x E 10


def read_counts() -> dict[str, dict[str, float]]:
    """Residue counts per source; stop if a table is missing or not 20 amino acids."""
    aa = set("ACDEFGHIKLMNPQRSTVWY")
    out = {}
    for name, path, col in [
        ("Swiss-Prot 2026_03", s1.SWISSPROT_COUNTS, 1),
        ("Human (Košmrlj 2008)", T / "suppfig1_human_aa_kosmrlj2008.tsv", 1),
    ]:
        check(path.exists(), f"{path} missing")
        delim = "\t" if path.suffix == ".tsv" else ","
        rows = list(csv.reader(path.open(), delimiter=delim))[1:]
        d = {r[0]: float(r[col]) for r in rows}
        check(
            set(d) == aa and all(v > 0 for v in d.values()),
            f"{path}: not 20 amino acids",
        )
        out[name] = d
    check(
        sum(out["Swiss-Prot 2026_03"].values()) == 209_008_777,
        "Swiss-Prot total changed",
    )
    check(
        sum(out["Human (Košmrlj 2008)"].values()) == 10_000,
        "human table is not per 10,000",
    )
    out["Uniform, 5% each"] = dict.fromkeys(aa, 1.0)
    return out


def shannon(d: dict[str, float], classes: list[str]) -> float:
    tot = sum(d.values())
    p = [sum(d[c] for c in g) / tot for g in classes]
    return -sum(v * math.log2(v) for v in p if v)


def read_calibration() -> dict[tuple[str, str, float], float]:
    """Observed / expected false hits per setting, method and cutoff (PR 232 subset)."""
    methods = ["region_run_evalue", "region_ka_evalue"]
    ratio = {}
    for row in csv.DictReader(
        (T / "suppfig1_scope40_evalue_check_v050.tsv").open(), delimiter="\t"
    ):
        name, _, method = row["name"].partition(".by_")
        e = float(row["reported_evalue"])
        if method in methods and int(row["n_hits_with_score"]) and e in CUTOFFS:
            fp = int(row["n_fp"])
            check(
                abs(fp / N_QUERIES - float(row["measured_fp_per_query"])) < 1e-8,
                f"{row['name']}: false hits per query do not match 5,713 queries",
            )
            ratio[name, method, e] = fp / N_QUERIES / e
    settings = sorted(
        {
            n
            for n, _, _ in ratio
            if all((n, m, e) in ratio for m in methods for e in CUTOFFS)
        }
    )
    check(
        len(settings) == N_SETTINGS,
        f"expected {N_SETTINGS} settings, got {len(settings)}",
    )
    return {
        (m, e): median(ratio[n, m, e] for n in settings)
        for m in methods
        for e in CUTOFFS
    }


def read_decoys() -> list[dict]:
    rows = list(
        csv.DictReader((T / "suppfig1_run_step_decoys_v060.tsv").open(), delimiter="\t")
    )
    check(len(rows) == 3, "decoy table needs 3 alphabets")
    for r in rows:
        for c in ("run", "step"):
            check(
                # A count above 240 is a result (E-values too optimistic), so only check it fits the axis.
                0 < int(r[c]) <= 1.15 * DECOY_EXPECTED,
                f"decoy {r['alphabet']} {c} = {r[c]}: zero, or above the axis (276); widen it",
            )
    return rows


def check_alphabets() -> None:
    """Stop if the classes typed in ALPHABETS differ from tables/suppfig1_24_values.csv."""
    table = {
        r["alphabet"]: sorted(r["classes"].split())
        for r in csv.DictReader((T / "suppfig1_24_values.csv").open())
    }
    for name, classes, _, _ in ALPHABETS:
        check(
            sorted(classes) == table.get(name),
            f"{name}: classes differ from suppfig1_24_values.csv",
        )


def main() -> None:
    check_alphabets()
    counts = read_counts()
    sources = list(counts)
    bits = {(a[0], s): shannon(counts[s], a[1]) for a in ALPHABETS for s in sources}
    calib = read_calibration()
    decoys = read_decoys()
    ref_bits = REF_K * bits["protein20", "Swiss-Prot 2026_03"]
    first_k = {
        a[0]: math.ceil(round(ref_bits / bits[a[0], "Swiss-Prot 2026_03"], 9))
        for a in ALPHABETS
    }
    # checks on the numbers the caption quotes
    check(
        f"{ref_bits:.2f}" == "29.18",
        f"reference is {ref_bits:.4f} bits, caption says 29.18",
    )
    check(
        [first_k[a[0]] for a in ALPHABETS] == [7, 13, 30, 277],
        f"first k changed: {first_k}; update the caption",
    )
    for m in ("region_run_evalue", "region_ka_evalue"):
        for e in CUTOFFS:
            check(
                0 <= calib[m, e] <= 1.15,
                f"median {m} at {e} = {calib[m, e]:.2f}: widen axis",
            )

    # values table, rounded so Python 3.10 and 3.12 write the same bytes
    with VALUES.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "alphabet_or_method", "source_or_cutoff", "value", "unit"])
        for (a, s), v in bits.items():
            w.writerow(["g", a, s, f"{v:.6f}", "bits per letter (Shannon)"])
        for a, k in first_k.items():
            v = bits[a, "Swiss-Prot 2026_03"]
            w.writerow(["h", a, "first k reaching 29.18 bits", k, "residues"])
            w.writerow(["h", a, f"bits at k={k}", f"{k * v:.6f}", "bits per k-mer"])
        for (m, e), v in calib.items():
            w.writerow(
                ["i_left", m, e, f"{v:.6f}", "median observed/expected, 22 settings"]
            )
        for r in decoys:
            for c in ("run", "step"):
                w.writerow(
                    ["i_right", r["alphabet"], c, r[c], "pairs at E<=10 (240 expected)"]
                )

    pf.use_style()
    w_mm, h_mm = pf.TWO_COLUMN_MM, 140.0
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))

    def ax_mm(x, y, w, h):  # y from the top
        return fig.add_axes([x / w_mm, 1 - (y + h) / h_mm, w / w_mm, h / h_mm])

    def text_mm(x, y, s, **kw):
        fig.text(x / w_mm, 1 - y / h_mm, s, **kw)

    # ---------------- g: classes and bits per letter ----------------
    text_mm(2, 4, "g", fontsize=8, fontweight="bold", va="top")
    text_mm(
        7,
        4.3,
        "Bits per letter: Shannon entropy, H = −Σ p log2(p), of each alphabet's classes",
        fontsize=7,
        va="top",
    )
    row_h, top = 13.0, 15.0
    text_mm(
        7,
        top - 2,
        "Classes (one box per letter)",
        fontsize=6,
        color=s1.GROUP_INK,
        va="bottom",
    )
    for i, (name, classes, col, what) in enumerate(ALPHABETS):
        y = top + i * row_h
        text_mm(7, y + 3.5, name, fontsize=7, color=col, fontweight="bold", va="center")
        text_mm(7, y + 7.0, what, fontsize=6, color=s1.GROUP_INK, va="center")
        bx = 32.0
        for j, g in enumerate(classes):
            wbox = 1.55 * len(g) + 1.6
            fill = [HYD, POL][j] if name == "hp_lehninger2" else BOX[j % 2]
            fig.patches.append(
                Rectangle(
                    (bx / w_mm, 1 - (y + 7.2) / h_mm),
                    (wbox - 0.3) / w_mm,
                    4.4 / h_mm,
                    transform=fig.transFigure,
                    color=fill,
                    lw=0,
                )
            )
            text_mm(
                bx + wbox / 2 - 0.15,
                y + 5.0,
                g,
                fontsize=5.5,
                family="monospace",
                ha="center",
                va="center",
            )
            bx += wbox
    # one bar axes per alphabet; x = source
    for i, (name, classes, col, _) in enumerate(ALPHABETS):
        ax = ax_mm(118, top + i * row_h + 1.0, 60, row_h - 3.5)
        vals = [bits[name, s] for s in sources]
        ax.bar(range(3), vals, width=0.55, color=col, lw=0)
        for x, v in enumerate(vals):
            ax.text(
                x, v + 0.15, f"{v:.3f}", ha="center", va="bottom", fontsize=6, color=col
            )
        ax.set_ylim(0, 4.5)
        ax.set_yticks([0, 2, 4])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TICKS if i == 3 else [], fontsize=6)
        ax.tick_params(axis="x", length=0 if i < 3 else 2)
        if i == 1:
            ax.set_ylabel("Bits per letter", fontsize=6, y=0.0)
    text_mm(
        118,
        top - 2,
        "Residue frequencies from (bits per letter on each bar)",
        fontsize=6,
        color=s1.GROUP_INK,
        va="bottom",
    )

    # ---------------- h: bits per k-mer ----------------
    y0 = 76.0
    text_mm(2, y0, "h", fontsize=8, fontweight="bold", va="top")
    text_mm(7, y0 + 0.3, "How long a k-mer carries 29.18 bits", fontsize=7, va="top")
    ax = ax_mm(16, y0 + 14, 68, 41)
    ax.axhline(ref_bits, color="#8c9ba5", lw=0.8, ls=(0, (4, 3)))
    for name, _, col, _ in ALPHABETS:
        b = bits[name, "Swiss-Prot 2026_03"]
        kmax = min(32, 38 / b)
        ax.plot([0, kmax], [0, kmax * b], color=col, lw=1.2, solid_capstyle="butt")
        k = first_k[name]
        if k <= 32:
            ax.plot(k, k * b, "o", color=col, ms=3.5)
            ax.text(
                k - 0.6,
                k * b + 1.2,
                str(k),
                ha="right",
                fontsize=6,
                color=col,
                fontweight="bold",
            )
    b = bits["cys2", "Swiss-Prot 2026_03"]
    ax.text(
        31.5,
        32 * b + 1.0,
        f"cys2: k = {first_k['cys2']} →",
        ha="right",
        fontsize=6,
        color=ALPHABETS[3][2],
        fontweight="bold",
    )
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 40)
    ax.set_xticks(range(0, 33, 4))
    ax.set_xlabel("k-mer length (residues)")
    ax.set_ylabel("Mean bits per k-mer")
    text_mm(
        16,
        y0 + 7.5,
        "k × H, Swiss-Prot frequencies, residues drawn independently.\n"
        "Dashed line: 29.18 bits, a 7-residue protein20 k-mer. "
        "Point: first whole k that reaches it",
        fontsize=5.5,
        color=s1.GROUP_INK,
        va="top",
    )

    # ---------------- i: E-value calibration ----------------
    x0 = 98.0
    text_mm(x0 - 5, y0, "i", fontsize=8, fontweight="bold", va="top")
    text_mm(
        x0,
        y0 + 0.3,
        "E-value calibration: observed / expected false hits",
        fontsize=7,
        va="top",
    )
    leg = [
        (
            Line2D([], [], color=RUN_INK, marker="o", ms=3, lw=1.0),
            "run E-value, raw (left)",
        ),
        (Patch(color=RUN_INK, lw=0), "run E-value, raw (right)"),
        (
            Line2D([], [], color=KA_INK, marker="s", ms=3, lw=1.0),
            "Karlin–Altschul E-value",
        ),
        (
            Patch(facecolor="white", edgecolor=RUN_INK, lw=0.8),
            "run E-value, step-adjusted: raw × (1 − p) / ln(1/p)",
        ),
        (Line2D([], [], color="black", lw=0.6, ls=":"), "observed = expected"),
    ]
    fig.legend(
        [h for h, _ in leg],
        [t for _, t in leg],
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(x0 / w_mm, 1 - (y0 + 4.5) / h_mm),
        frameon=False,
        fontsize=5.5,
        handlelength=1.8,
        columnspacing=1.0,
        borderaxespad=0,
    )
    yA, hA = y0 + 21, 34
    axl = ax_mm(x0 + 8, yA, 38, hA)
    xs = range(len(CUTOFFS))
    axl.plot(
        xs,
        [calib["region_ka_evalue", e] for e in CUTOFFS],
        color=KA_INK,
        marker="s",
        ms=3,
        lw=1.0,
    )
    axl.plot(
        xs,
        [calib["region_run_evalue", e] for e in CUTOFFS],
        color=RUN_INK,
        marker="o",
        ms=3,
        lw=1.0,
    )
    axl.axhline(1, color="black", lw=0.6, ls=":")
    axl.set_xticks(list(xs))
    axl.set_xticklabels([f"{e:g}" for e in CUTOFFS])
    axl.set_xlabel("E-value cutoff")
    axl.set_ylabel("Observed / expected")
    axl.set_ylim(0, 1.15)
    axl.set_title(
        "SCOPe40, kmerseek v0.5.0\nmedian of 22 settings, 5,713 queries",
        fontsize=6,
        pad=3,
    )
    axr = ax_mm(x0 + 52, yA, 30, hA)
    for j, r in enumerate(decoys):
        axr.bar(j - 0.18, int(r["run"]) / DECOY_EXPECTED, 0.34, color=RUN_INK, lw=0)
        axr.bar(
            j + 0.18,
            int(r["step"]) / DECOY_EXPECTED,
            0.34,
            facecolor="white",
            edgecolor=RUN_INK,
            lw=0.8,
        )
    axr.axhline(1, color="black", lw=0.6, ls=":")
    labels = {"H/P": "hp_lehninger2", "GBMR4": "gbmr4", "Protein20": "protein20"}
    axr.set_xticks(range(3))
    axr.set_xticklabels(
        [f"{labels[r['alphabet']]}\nk = {r['k']}" for r in decoys], fontsize=5.5
    )
    axr.set_ylim(0, 1.15)
    axr.set_yticklabels([])
    axr.set_title(
        "Shuffled decoys, kmerseek v0.6\n25 queries, E ≤ 10, 240 expected",
        fontsize=6,
        pad=3,
    )

    s1.assert_no_text_collisions(fig)
    s1.save(fig, STEM)
    print(f"wrote {STEM}.pdf/.png/.svg ({w_mm} x {h_mm:.0f} mm) and {VALUES}")
    for a, _, _, _ in ALPHABETS:
        print(a, *(f"{bits[a, s]:.3f}" for s in sources), "first k", first_k[a])


if __name__ == "__main__":
    main()
