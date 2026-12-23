"""Older one-page figure of the 24 amino-acid alphabets and the HP alphabet table.

This is figures/sf1_alphabets, not the paper's Supplementary Fig. 1 (docs/figure1/SuppFig1).

a  The residues in each class of all 24 alphabets. Box width = the class's share of
   residues in UniRef50 2026_04.
b  The class each of the eight HP alphabets (names starting with hp_) gives each
   amino acid.

Inputs (nothing is recomputed from alignments):
  tables/suppfig1_24_values.csv            classes of the 24 alphabets (from commit 3f400df)
  tables/figure1b_class_frequencies_7056544.tsv
                                           UniRef50 2026_04 class shares, copied unchanged
                                           from docs/figure1b/class_frequencies.tsv at
                                           commit 7056544 (PR 257)
  tables/suppfig1_alphabets_source.rs      kmerseek alphabets.rs snapshot, used only to
                                           check which HP class is hydrophobic

Panel a is the panel a block of ``draw`` in scripts/plot_suppfig1_24.py (3f400df), with
grey boxes instead of blue. Panel b is the drawing code of
scripts/plot_hp_borderline_residues.py (b450b3c3), reading eight alphabets from the csv.
Neither of those scripts is changed.

Writes figures/sf1_alphabets.{pdf,svg,png} and tables/sf1_alphabets.tsv.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf

VALUES = REPO / "tables/suppfig1_24_values.csv"
SHARES = REPO / "tables/figure1b_class_frequencies_7056544.tsv"
SOURCE_RS = REPO / "tables/suppfig1_alphabets_source.rs"
STEM = REPO / "figures/sf1_alphabets"
TABLE = REPO / "tables/sf1_alphabets.tsv"
DATASET, RELEASE = "UniRef50", "2026_04"
DATABASE = f"{DATASET} {RELEASE}"
STANDARD = "ACDEFGHIKLMNPQRSTVWY"

SIZE_GROUPS = [
    ("20 letters", 20, 20),
    ("12–18 letters", 12, 18),
    ("4–8 letters", 4, 8),
    ("2–3 letters", 2, 3),
]

# Colours. Gold and blue mean hydrophobic and polar only (docs/figure1/figure.py, fe176b4).
GREY_A = "#D9D9D9"  # panel a: the two greys only separate neighbouring classes
GREY_B = "#BDBDBD"
C_H = "#E69F00"  # hydrophobic
C_P = "#56B4E9"  # polar
C_C = "#999999"  # cysteine in its own class
FILL = {"h": C_H, "p": C_P, "c": C_C}
INK = {"h": "black", "p": "black", "c": "white"}
CLASS_NAME = {"h": "hydrophobic", "p": "polar", "c": "cysteine in its own class"}
GROUP_INK = "#595959"
MONO = "Courier New"

ALWAYS_H = "AFILMV"
BORDERLINE = "CGPWY"
ALWAYS_P = "DEHKNQRST"
GROUPS = [
    (ALWAYS_H, "h in all eight"),
    (BORDERLINE, "differs"),
    (ALWAYS_P, "p in all eight"),
]
EXPECTED_N_IN_H = {"C": 4, "G": 3, "P": 5, "W": 7, "Y": 7}

# ---- layout, mm at printed size; y grows downward from the top edge ------------------
W = pf.TWO_COLUMN_MM
LETTER_PT = 8
TEXT_PT = 6
# panel a
A_X0, A_W = 27.0, 51.0  # class bars
A_TOP = 15.5  # top of the row block
ROW_MM = 4.6
GROUP_GAP_MM = 4.2
BAR_MM = 3.0
A_BOTTOM = 10.0  # x axis ticks and label
# panel b (the 89 mm layout of plot_hp_borderline_residues.py, moved right by B_DX)
B_DX = 94.0
NAME_RIGHT = B_DX + 26.0
X0 = B_DX + 27.2
PITCH = 2.30
SQ = 2.02
GAP = 1.0
COUNT_X = B_DX + 79.8
ROW_B = 2.55
B_LEGEND_Y = 6.4
B_GROUP_Y = B_LEGEND_Y + 5.2
B_RES_Y = B_GROUP_Y + 3.2
B_FIRST_ROW_Y = B_RES_Y + 2.9


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit("STOP, figure not drawn: " + msg)


# ---------------------------------------------------------------------------
# Inputs and checks
# ---------------------------------------------------------------------------
def read_values() -> list[dict]:
    with VALUES.open() as f:
        rows = [
            {
                "alphabet": r["alphabet"],
                "n_letters": int(r["n_letters"]),
                "classes": r["classes"].split(),
            }
            for r in csv.DictReader(f)
        ]
    check(len(rows) == 24 and len({r["alphabet"] for r in rows}) == 24, "24 alphabets")
    for r in rows:
        check(len(r["classes"]) == r["n_letters"], f"{r['alphabet']}: class count")
        check(
            sorted("".join(r["classes"])) == sorted(STANDARD),
            f"{r['alphabet']}: classes do not cover the 20 amino acids once",
        )
    return rows


def add_shares(rows: list[dict]) -> None:
    """Put the UniRef50 share of each class on each row, in the csv's class order."""
    shares: dict[tuple[str, frozenset], float] = {}
    with SHARES.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["dataset"] == DATASET:
                check(r["release"] == RELEASE, f"{DATASET} release {r['release']}")
                shares[(r["alphabet"], frozenset(r["residues"]))] = float(
                    r["probability"]
                )
    check(
        {a for a, _ in shares} == {r["alphabet"] for r in rows},
        f"{DATASET} shares and the csv name different alphabets",
    )
    for r in rows:
        keys = [(r["alphabet"], frozenset(c)) for c in r["classes"]]
        check(
            set(keys) == {k for k in shares if k[0] == r["alphabet"]},
            f"{r['alphabet']}: classes differ between the csv and the {DATASET} table",
        )
        r["shares"] = [shares[k] for k in keys]
        check(abs(sum(r["shares"]) - 1) < 1e-9, f"{r['alphabet']}: shares sum to 1")


def order_rows(rows: list[dict]) -> list[dict]:
    """Size groups top to bottom; more letters first, ties alphabetical. In 2-3 letters:
    cys2, then three-letter hp_* (alphabetical), then two-letter hp_* (alphabetical)."""
    out = []
    for i, (_, lo, hi) in enumerate(SIZE_GROUPS):
        sel = [r for r in rows if lo <= r["n_letters"] <= hi]
        if i == len(SIZE_GROUPS) - 1:
            key = (
                lambda r: (0, 0, "")
                if r["alphabet"] == "cys2"
                else (1, -r["n_letters"], r["alphabet"])
            )
            check(
                all(r["alphabet"] == "cys2" or r["alphabet"].startswith("hp_") for r in sel),
                "2-3 letter group holds an alphabet that is neither cys2 nor hp_*",
            )
        else:
            key = lambda r: (-r["n_letters"], r["alphabet"])
        for r in sorted(sel, key=key):
            r["size_group"] = i
            out.append(r)
    names = [r["alphabet"] for r in out]
    print("drawn order:", *[f"{i}. {n}" for i, n in enumerate(names, 1)], sep="\n  ")
    check(len(out) == 24, "rows lost while ordering")
    check(all(n.startswith("hp_") for n in names[-8:]), "last eight rows are not hp_*")
    check(names[-9] == "cys2", "cys2 is not ninth from the end")
    print("CHECK row order: last eight start with hp_, cys2 is ninth from the end")
    return out


def hp_classes(rows: list[dict]) -> dict[str, dict[str, str]]:
    """{alphabet: {residue: h | p | c}} for the hp_* rows, in drawn order."""
    src = SOURCE_RS.read_text()
    moltype = dict(re.findall(r'Self::(\w+)\s*=>\s*"(hp_\w+)"', src))
    table = dict(re.findall(r"Self::(\w+)\s*=>\s*&([A-Z0-9_]+)", src))
    builds = {
        name: re.findall(r'b"([A-Z]*)"', args)
        for name, args in re.findall(
            r"static\s+([A-Z0-9_]+)\s*:\s*LazyLock<HashMap<u8,\s*u8>>\s*=\s*"
            r"LazyLock::new\(\|\|\s*build_hpc?\(([^)]*)\)\);",
            src,
        )
    }
    source_h = {name: set(builds[table[v]][0]) for v, name in moltype.items()}

    out = {}
    for r in rows:
        name = r["alphabet"]
        if not name.startswith("hp_"):
            continue
        cl = r["classes"]
        (h,) = [c for c in cl if set(ALWAYS_H) <= set(c)]
        (p,) = [c for c in cl if set(ALWAYS_P) <= set(c)]
        rest = [c for c in cl if c not in (h, p)]
        check(rest in ([], ["C"]), f"{name}: third class is not C alone: {rest}")
        check(set(h) == source_h[name], f"{name}: h class differs from alphabets.rs")
        lab = {a: "h" for a in h} | {a: "p" for a in p} | {a: "c" for a in "".join(rest)}
        out[name] = lab
    check(len(out) == 8, f"expected eight hp_* alphabets, found {len(out)}")
    check(
        out["hp_pbotc_1st_ed_hpc3"]
        == {a: "h" for a in "AFILMPVWY"} | {a: "p" for a in "DEGHKNQRST"} | {"C": "c"},
        "hp_pbotc_1st_ed_hpc3 is not AFILMPVWY / DEGHKNQRST / C",
    )
    all_h = "".join(a for a in STANDARD if all(c[a] == "h" for c in out.values()))
    all_p = "".join(a for a in STANDARD if all(c[a] == "p" for c in out.values()))
    differ = "".join(a for a in STANDARD if a not in all_h + all_p)
    print(f"CHECK B3: h in all eight {all_h}; p in all eight {all_p}; differ {differ}")
    check(sorted(all_h) == sorted(ALWAYS_H), f"h in all eight is {all_h}")
    check(sorted(all_p) == sorted(ALWAYS_P), f"p in all eight is {all_p}")
    check(sorted(differ) == sorted(BORDERLINE), f"differing residues are {differ}")
    n_in_h = {a: sum(c[a] == "h" for c in out.values()) for a in BORDERLINE}
    print("alphabets with the residue in h:", n_in_h)
    check(n_in_h == EXPECTED_N_IN_H, f"counts in h {n_in_h}")
    check(
        sorted(n for n, c in out.items() if c["C"] == "c")
        == ["hp_lehninger_hpc3", "hp_pbotc_1st_ed_hpc3"],
        "alphabets with cysteine in its own class",
    )
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def row_positions(rows):
    """y (mm from the top of the row block) of each row's centre and each group label."""
    ys, labels, y, prev = [], [], 0.0, None
    for r in rows:
        g = r["size_group"]
        if g != prev:
            y += GROUP_GAP_MM
            labels.append((SIZE_GROUPS[g][0], y - GROUP_GAP_MM / 2))
            prev = g
        ys.append(y + ROW_MM / 2)
        y += ROW_MM
    return ys, labels, y


def text_width_mm(fig, t) -> float:
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    return bb.width / fig.dpi / pf.MM


def col_x(j: int) -> float:
    group = (j >= len(ALWAYS_H)) + (j >= len(ALWAYS_H) + len(BORDERLINE))
    return X0 + j * PITCH + group * GAP


def square(ax, x, y, cls):
    ax.add_patch(
        Rectangle((x, y - SQ / 2), SQ, SQ, facecolor=FILL[cls], edgecolor="none")
    )
    ax.text(x + SQ / 2, y, cls, fontsize=TEXT_PT, color=INK[cls],
            ha="center", va="center_baseline")  # fmt: skip


def draw(rows, hp):
    ys, group_labels, block = row_positions(rows)
    height = A_TOP + block + A_BOTTOM
    check(height <= pf.MAX_HEIGHT_MM, f"page is {height:.1f} mm tall")
    fig = plt.figure(figsize=(W * pf.MM, height * pf.MM))
    fig.set_layout_engine(None)
    ax = fig.add_axes((0, 0, 1, 1))  # canvas in mm, y down
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.set_axis_off()

    # ---- panel a ----------------------------------------------------------------
    ax.text(0.5, 0.5, "a", fontsize=LETTER_PT, fontweight="bold", va="top")
    ax.text(A_X0, 0.8, f"Classes; width = share of {DATABASE} residues",
            fontsize=TEXT_PT, va="top")  # fmt: skip
    # Legend before the marks: one entry.
    sw = 2.2
    ax.add_patch(Rectangle((A_X0, 4.6), sw, BAR_MM, facecolor=GREY_A, edgecolor="white", lw=0.4))
    ax.add_patch(Rectangle((A_X0 + sw, 4.6), sw, BAR_MM, facecolor=GREY_B, edgecolor="white", lw=0.4))
    ax.text(
        A_X0 + 2 * sw + 1.0,
        4.4,
        f"one box = one class;\nwidth = its share of residues in {DATABASE};\n"
        "the two greys only separate neighbours",
        fontsize=TEXT_PT,
        va="top",
        linespacing=1.15,
    )

    for (y, r) in zip(ys, rows):
        ax.text(A_X0 - 1.2, A_TOP + y, r["alphabet"], fontsize=TEXT_PT, ha="right",
                va="center")  # fmt: skip
    for text, y in group_labels:
        ax.text(A_X0 - 1.2, A_TOP + y, text, fontsize=5.5, style="italic",
                color=GROUP_INK, ha="right", va="center")  # fmt: skip

    ax_a = fig.add_axes(
        (A_X0 / W, A_BOTTOM / height, A_W / W, block / height)
    )
    ax_a.set_ylim(block, 0)
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlim(0, 100)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel(f"Share of {DATABASE} residues (%)")
    mm_per_pct = A_W / 100
    char_mm = 5.5 / 72 * 25.4 * 0.6  # Courier New advance is 0.6 em
    out_char_mm = 5 / 72 * 25.4 * 0.6
    for y, r in zip(ys, rows):
        x = 0.0
        prev_right = -1.0
        for i, (c, q) in enumerate(zip(r["classes"], r["shares"])):
            w = 100 * q
            ax_a.add_patch(
                Rectangle((x, y - BAR_MM / 2), w, BAR_MM,
                          facecolor=GREY_A if i % 2 == 0 else GREY_B,
                          edgecolor="white", lw=0.4)
            )  # fmt: skip
            if len(c) * char_mm + 0.3 <= w * mm_per_pct:
                ax_a.text(x + w / 2, y, c, ha="center", va="center", family=MONO,
                          fontsize=5.5)  # fmt: skip
            else:
                half = len(c) * out_char_mm / mm_per_pct / 2
                cx = min(max(x + w / 2, prev_right + 0.25 / mm_per_pct + half), 100 - half)
                shift = abs(cx - (x + w / 2)) * mm_per_pct
                check(shift <= 1.5, f"label {c} of {r['alphabet']} sits {shift:.1f} mm off")
                ax_a.text(cx, y - BAR_MM / 2 - 0.15, c, ha="center", va="bottom",
                          family=MONO, fontsize=5)  # fmt: skip
                prev_right = cx + half
            x += w
        check(abs(x - 100) < 1e-6, f"{r['alphabet']}: shares do not sum to 100%")

    # ---- panel b ----------------------------------------------------------------
    order = [r["alphabet"] for r in rows if r["alphabet"].startswith("hp_")]
    ax.text(B_DX - 6.0, 0.5, "b", fontsize=LETTER_PT, fontweight="bold", va="top")
    x = B_DX - 6.0  # legend starts under the panel letter
    for cls in "hpc":
        square(ax, x, B_LEGEND_Y, cls)
        t = ax.text(x + SQ + 0.8, B_LEGEND_Y, CLASS_NAME[cls], fontsize=TEXT_PT,
                    va="center_baseline")  # fmt: skip
        x = x + SQ + 0.8 + text_width_mm(fig, t) + 3.0
    residues = ALWAYS_H + BORDERLINE + ALWAYS_P
    j = 0
    for group_res, label in GROUPS:
        left, right = col_x(j), col_x(j + len(group_res) - 1) + SQ
        ax.text((left + right) / 2, B_GROUP_Y, label, fontsize=TEXT_PT, ha="center",
                va="baseline")  # fmt: skip
        ax.plot([left, right], [B_GROUP_Y + 0.8] * 2, color="black", lw=0.5,
                solid_capstyle="butt")  # fmt: skip
        j += len(group_res)
    for j, r in enumerate(residues):
        ax.text(col_x(j) + SQ / 2, B_RES_Y, r, family=MONO, fontsize=6.5,
                ha="center", va="baseline")  # fmt: skip
    ax.text(COUNT_X, B_RES_Y, "residues\nin h\n(of 20)", fontsize=TEXT_PT,
            ha="center", va="baseline", linespacing=1.1)  # fmt: skip
    for i, name in enumerate(order):
        y = B_FIRST_ROW_Y + i * ROW_B
        ax.text(NAME_RIGHT, y, name, fontsize=TEXT_PT, ha="right",
                va="center_baseline")  # fmt: skip
        for j, r in enumerate(residues):
            square(ax, col_x(j), y, hp[name][r])
        n_h = sum(c == "h" for c in hp[name].values())
        ax.text(COUNT_X, y, str(n_h), fontsize=TEXT_PT, ha="center",
                va="center_baseline")  # fmt: skip
    return fig, ax, height


def check_layout(fig) -> None:
    """Every text inside the page; no two texts overlap; no text on a square or bar it
    does not belong to."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        check(
            bb.x0 >= fb.x0 - 0.5 and bb.x1 <= fb.x1 + 0.5
            and bb.y0 >= fb.y0 - 0.5 and bb.y1 <= fb.y1 + 0.5,
            f"text leaves the page: {t.get_text()!r}",
        )  # fmt: skip
        texts.append((t.get_text(), bb.expanded(0.97, 0.80)))
    for i, (s1, b1) in enumerate(texts):
        for s2, b2 in texts[i + 1 :]:
            check(not b1.overlaps(b2), f"text {s1!r} overlaps text {s2!r}")
    patches = [p.get_window_extent(r) for a in fig.axes for p in a.patches]
    for s, bb in texts:
        centre = bb.get_points().mean(0)
        for p in patches:
            if bb.overlaps(p) and not p.contains(*centre):
                # A label may touch only the box it is printed in.
                check(False, f"text {s!r} overlaps a box it is not in")
    print(f"CHECK layout: {len(texts)} texts, {len(patches)} boxes, no overlaps, on page")


def write_table(rows, hp, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["drawn_row", "size_group", "alphabet", "n_letters", "classes",
                    "class_shares", "share_source", "n_residues_hydrophobic",
                    f"hp_class_of_{STANDARD}"])  # fmt: skip
        for i, r in enumerate(rows, 1):
            name = r["alphabet"]
            w.writerow([
                i, SIZE_GROUPS[r["size_group"]][0], name, r["n_letters"],
                " ".join(r["classes"]), " ".join(f"{q:.6f}" for q in r["shares"]),
                f"{DATASET} {RELEASE}",
                sum(c == "h" for c in hp[name].values()) if name in hp else "",
                "".join(hp[name][a] for a in STANDARD) if name in hp else "",
            ])  # fmt: skip


def main() -> int:
    rows = read_values()
    add_shares(rows)
    rows = order_rows(rows)
    hp = hp_classes(rows)
    for name, c in hp.items():
        print(f"  {name:26s} CGPWY={''.join(c[a] for a in BORDERLINE)} "
              f"in_h={sum(v == 'h' for v in c.values())}")  # fmt: skip

    pf.use_style()
    mpl.rcParams["savefig.bbox"] = None  # keep the page exactly 183 mm wide
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    mpl.rcParams["svg.hashsalt"] = "sf1_alphabets"
    fig, _, height = draw(rows, hp)
    check_layout(fig)
    pf.save(fig, STEM, formats=("pdf", "svg", "png"))
    print(f"wrote {STEM}.pdf/.svg/.png ({W} x {height:.1f} mm)")
    svg = STEM.with_suffix(".svg").read_text()
    slash_form = "H" + "/" + "P"  # the spelling of HP the figure must not use
    check(slash_form not in svg, f"the SVG contains {slash_form!r}")
    print(f"CHECK: no {slash_form!r} in the SVG")
    write_table(rows, hp, TABLE)
    print("wrote", TABLE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
