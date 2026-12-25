#!/usr/bin/env python3
"""Older figures/SuppFig1.pdf, panels g-i: the old Figure 1 panels b-d (PR 248).

Run scripts/assemble_suppfig1.py afterwards: it joins the pages and lists their checksums.

With --sf1 it draws panel e of the new Supplementary Fig. 1 instead.

Olga chose to move them as they were (2026-12-20). The drawing code is a matplotlib port
of docs/figure1/panel_b.py and figure.py at 2024-kmerseek-analysis commit c14d78f6
(PR 255, branch codex/figure1-v12-history), with the fixes from that PR's code review:

* g: bits per letter by Shannon entropy, H = -sum(p log2 p), for four alphabets, from
  three residue frequency sources. The UniRef and BFD columns, which had no counts, are
  left out, and a missing input stops the script instead of falling back.
* h: bits per k-mer, k x H, against k. A point marks the first whole k that reaches the
  29.18 bits of a seven-residue protein20 k-mer.
* i: E-value calibration, observed / expected chance hits of shuffled SCOPe40 queries,
  kmerseek 0.6.0, median over 22 settings (PR 259's searches). It replaced both halves of
  the old panel (0.5.0 SCOPe40 and 25 shuffled decoy queries) at Olga's request, 2026-12-21.

Panel b of the older figures/SuppFig1.pdf uses collision information, -log2(sum p^2), which gives
fewer bits than Shannon entropy when one class dominates (cys2: 0.040 against 0.106).

Inputs, all in tables/:
  swissprot_2026_03_residue_counts.csv   Swiss-Prot 2026_03, 209,008,777 residues
  suppfig1_human_aa_kosmrlj2008.tsv      human residues per 10,000, Kosmrlj et al. 2008,
                                         PNAS, Table S1 (copied from c14d78f6 panel_b.py)
  suppfig1_evalue_calibration_v060_median.tsv
  suppfig1_evalue_calibration_v060_by_setting.tsv
                                         copies of ratios_median.tsv and ratios_by_setting.tsv
                                         in analysis/figure1d-v7/results/tables/ at commit
                                         6f562a0e (PR 259)
Writes figures/suppfig1_24_alphabets_ghi.{pdf,svg,png} and tables/suppfig1_ghi_values.csv.

    python scripts/plot_suppfig1_ghi.py
    python scripts/plot_suppfig1_ghi.py --sf1   only the E-value panel, as panel e of the new
                                                Supplementary Fig. 1:
                                                figures/suppfig1_evalue_full_width.*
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
from matplotlib.patches import Rectangle  # noqa: E402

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
SCORES = [  # column prefix in the tables, name, ink, marker
    ("step", "run E-value, step-adjusted", "black", "^"),
    ("ka", "Karlin–Altschul E-value", KA_INK, "s"),
    ("run", "run E-value, raw", RUN_INK, "o"),
]
N_SETTINGS = 22
N_CUTOFFS = 17
SHUFFLED_QUERIES = 3 * 5713  # three shuffles of each SCOPe40 query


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


def read_calibration() -> tuple[dict[str, list[dict]], dict[str, dict[str, float]]]:
    """Medians per cutoff for each score, and each setting's ratio at E <= 1.

    Both use the regions that have all three E-values (score columns ending in _m)."""
    med: dict[str, list[dict]] = {}
    ratios: dict[tuple[str, str], list[float]] = {}
    at_one: dict[str, dict[str, float]] = {}
    path = T / "suppfig1_evalue_calibration_v060_by_setting.tsv"
    for r in csv.DictReader(path.open(), delimiter="\t"):
        if r["set"] == "primary" and r["score_col"].endswith("_m"):
            ratios.setdefault((r["score_col"], r["cutoff_log10"]), []).append(
                float(r["R"])
            )
            if float(r["cutoff_log10"]) == 0:
                at_one.setdefault(r["score_col"][:-2], {})[r["setting"]] = float(r["R"])
    path = T / "suppfig1_evalue_calibration_v060_median.tsv"
    for r in csv.DictReader(path.open(), delimiter="\t"):
        if r["set"] != "primary" or not r["score_col"].endswith("_m"):
            continue
        v = {
            c: float(r[c])
            for c in ("cutoff", "median_R", "lo95", "hi95", "expected_per_setting")
        }
        v["sparse"] = r["sparse"] == "1"
        each = ratios[r["score_col"], r["cutoff_log10"]]
        check(
            len(each) == N_SETTINGS and abs(median(each) - v["median_R"]) < 1e-9,
            f"{r['score_col']} at {v['cutoff']:g}: median does not match the 22 settings",
        )
        check(
            abs(v["expected_per_setting"] / (SHUFFLED_QUERIES * v["cutoff"]) - 1) < 1e-6
            and v["sparse"] == (v["expected_per_setting"] < 20),
            f"{r['score_col']} at {v['cutoff']:g}: expected chance hits do not fit 17,139 queries",
        )
        check(
            0 <= v["lo95"] <= v["median_R"] <= v["hi95"] <= 1.15,
            "interval leaves the axis",
        )
        med.setdefault(r["score_col"][:-2], []).append(v)
    for key, *_ in SCORES:
        med[key].sort(key=lambda v: v["cutoff"])
        check(len(med[key]) == N_CUTOFFS, f"{key}: expected {N_CUTOFFS} cutoffs")
    return med, at_one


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
    calib, at_one = read_calibration()
    closer = sum(
        abs(at_one["step"][n] - 1) < abs(at_one["run"][n] - 1) for n in at_one["run"]
    )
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
        for key, *_ in SCORES:
            for v in calib[key]:
                for col, unit in [
                    ("median_R", "median observed/expected, 22 settings"),
                    ("lo95", "lower end of 95% interval"),
                    ("hi95", "upper end of 95% interval"),
                ]:
                    w.writerow(["i", key, f"{v['cutoff']:.4g}", f"{v[col]:.6f}", unit])
        for key in ("run", "step"):
            for n, v in sorted(at_one[key].items()):
                w.writerow(
                    ["i_setting", key, n, f"{v:.6f}", "observed/expected at E<=1"]
                )
        w.writerow(
            [
                "i_setting",
                "step",
                "closer to 1 than run",
                closer,
                "settings of 22, E<=1",
            ]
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
        "Bits per letter, by source of the residue frequencies",
        fontsize=6,
        color=s1.GROUP_INK,
        va="bottom",
    )

    # ---------------- h: bits per k-mer ----------------
    y0 = 76.0
    text_mm(2, y0, "h", fontsize=8, fontweight="bold", va="top")
    text_mm(
        7,
        y0 + 0.3,
        "k-mer length that matches 7 amino acid letters",
        fontsize=7,
        va="top",
    )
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
        "Chance hits, observed / expected from the E-value",
        fontsize=7,
        va="top",
    )
    text_mm(
        x0,
        y0 + 4.6,
        "Shuffled SCOPe40 queries, Kmerseek 0.6.0, median of 22 settings",
        fontsize=5.5,
        color=s1.GROUP_INK,
        va="top",
    )
    leg = [
        (Line2D([], [], color=ink, marker=mk, ms=3, lw=1.0), name)
        for _, name, ink, mk in SCORES
    ] + [
        (Line2D([], [], color="black", lw=0.6, ls=":"), "observed = expected"),
        (
            Line2D(
                [],
                [],
                color="none",
                marker="o",
                ms=3,
                mfc="white",
                mec="black",
                mew=0.7,
            ),
            "open: under 20 hits expected",
        ),
        (Line2D([], [], color=RUN_INK, lw=0.5), "vertical line: 95% interval"),
    ]
    fig.legend(
        [h for h, _ in leg],
        [t for _, t in leg],
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(x0 / w_mm, 1 - (y0 + 7.8) / h_mm),
        frameon=False,
        fontsize=5.5,
        handlelength=1.8,
        columnspacing=1.5,
        borderaxespad=0,
    )
    ax = ax_mm(x0 + 9, y0 + 20, 72, 35)  # its bottom lines up with panel h's
    for z, (key, _, ink, mk) in enumerate(SCORES):
        d = calib[key]
        x = [math.log10(v["cutoff"]) for v in d]
        ax.vlines(x, [v["lo95"] for v in d], [v["hi95"] for v in d], color=ink, lw=0.5)
        ax.plot(x, [v["median_R"] for v in d], color=ink, lw=1.0, zorder=3 + z)
        for a, v in zip(x, d):
            ax.plot(a, v["median_R"], marker=mk, ms=3, mec=ink, mew=0.7, zorder=6 + z,
                    mfc="white" if v["sparse"] else ink, ls="none")  # fmt: skip
    ax.axhline(1, color="black", lw=0.6, ls=":")
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xlabel("E-value cutoff")
    ax.set_ylabel("Observed / expected")
    ax.set_ylim(0, 1.15)

    s1.assert_no_text_collisions(fig)
    s1.save(fig, STEM)
    print(f"wrote {STEM}.pdf/.png/.svg ({w_mm} x {h_mm:.0f} mm) and {VALUES}")
    for a, _, _, _ in ALPHABETS:
        print(a, *(f"{bits[a, s]:.3f}" for s in sources), "first k", first_k[a])
    print(
        f"step-adjusted closer to 1 than raw at E <= 1: {closer} of {N_SETTINGS} settings"
    )


def draw_evalue_only() -> None:
    """Panel e of Supplementary Fig. 1 (2026-12-22): the E-value panel alone, across
    a 7.2 inch page. Title, key and note on the left; the plot to their right."""
    calib, _ = read_calibration()
    highest = {name: max(v["median_R"] for v in calib[key]) for key, name, *_ in SCORES}
    old_title = "Chance hits, observed / expected from the E-value"
    over = {n: v for n, v in highest.items() if v >= 1}
    print(
        "highest plotted observed / expected:",
        {n: round(v, 4) for n, v in highest.items()},
    )
    # Panel d of the page has round points, open for the first k at which a possible
    # k-mer never appears, so none here.
    scores = [(*s[:3], "D" if s[0] == "run" else s[3]) for s in SCORES]
    pf.use_style()
    w_mm, h_mm = 7.2 * 25.4, 36.0
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))

    def text_mm(x, y, s, **kw):
        fig.text(x / w_mm, 1 - y / h_mm, s, va="top", **kw)

    text_mm(1.0, 0.8, "e", fontsize=8, fontweight="bold")
    if over:  # a line reaches 1: keep the old title
        print("title kept, a plotted value is 1.0 or above:", over)
        text_mm(6, 1.1, old_title, fontsize=7)
        y = 5.4
    else:
        text_mm(
            6,
            1.1,
            "The median setting gives fewer chance hits than expected,\nfor all three E-values",
            fontsize=7,
        )
        text_mm(6, 8.2, old_title, fontsize=6)
        y = 11.6
    text_mm(6, y, "Shuffled SCOPe40 queries, Kmerseek 0.6.0, median of 22 settings",
            fontsize=5.5, color=s1.GROUP_INK)  # fmt: skip
    leg = [
        (Line2D([], [], color=ink, marker=mk, ms=3, lw=1.0), name)
        for _, name, ink, mk in scores
    ] + [
        (Line2D([], [], color="black", lw=0.6, ls=":"), "observed = expected"),
        (
            Line2D([], [], color="none", marker="^", ms=3, mfc="white", mec="black",
                   mew=0.7),
            "open: under 20 hits expected",
        ),
        (  # drawn over each other: a point with its interval through it
            (
                Line2D([], [], color="none", marker="|", ms=8, mec="black", mew=0.5),
                Line2D([], [], color="none", marker="^", ms=3, mfc="black", mec="black"),
            ),
            "95% interval",
        ),
    ]  # fmt: skip
    fig.legend(
        [h for h, _ in leg], [t for _, t in leg], loc="upper left", ncol=2,
        bbox_to_anchor=(6 / w_mm, 1 - (y + 4.0) / h_mm), frameon=False, fontsize=5.5,
        handlelength=1.8, columnspacing=1.5, borderaxespad=0,
    )  # fmt: skip
    ax = fig.add_axes([92 / w_mm, 8.0 / h_mm, 86 / w_mm, 25.5 / h_mm])
    for z, (key, _, ink, mk) in enumerate(scores):
        d = calib[key]
        x = [math.log10(v["cutoff"]) for v in d]
        ax.vlines(x, [v["lo95"] for v in d], [v["hi95"] for v in d], color=ink, lw=0.5)
        ax.plot(x, [v["median_R"] for v in d], color=ink, lw=1.0, zorder=3 + z)
        for a, v in zip(x, d):
            ax.plot(a, v["median_R"], marker=mk, ms=3, mec=ink, mew=0.7, zorder=6 + z,
                    mfc="white" if v["sparse"] else ink, ls="none")  # fmt: skip
    ax.axhline(1, color="black", lw=0.6, ls=":")
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_xlabel("E-value cutoff")
    ax.set_ylabel("Observed / expected")
    ax.set_ylim(0, 1.15)
    s1.assert_no_text_collisions(fig)
    s1.save(fig, REPO / "figures/suppfig1_evalue_full_width")
    print(
        f"wrote figures/suppfig1_evalue_full_width.pdf/.png/.svg ({w_mm} x {h_mm:.0f} mm)"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--sf1"]:
        draw_evalue_only()
    elif sys.argv[1:]:
        raise SystemExit(f"STOP: unknown arguments {sys.argv[1:]}; use --sf1 or none")
    else:
        main()
