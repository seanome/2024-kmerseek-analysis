#!/usr/bin/env python3
"""Class agreement against sequence identity in one figure, in place of 11 small plots.

a: mean Cohen's kappa in ten bins of sequence identity.
b: number of pairs in each bin.
c: class agreement expected by chance, one value per alphabet.

Replaces the layout of draw_by_identity in sf1_pfam_class_agreement_figure.py, which stays
as it is. Pairs are Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions.

Input: the per-pair table, one row per pair and alphabet, from

    python scripts/sf1_pfam_class_agreement.py pairs --workers 8 \
        --pairs /Users/olga/data/pfam/230_pfam_seed_pair_alignments.parquet \
        --out /Users/olga/data/pfam/sf1_pfam_pair_class_agreement.parquet

The script stops before drawing if the counts, kappa or chance values are not the expected
ones, or if chance agreement changes with identity by more than 3 percentage points.

kappa is averaged over the pairs where it is defined (chance below 100%), the rule of
sf1_pfam_class_agreement.py. Only cys2 has pairs where it is not. Chance agreement is
averaged over every pair, those included.

    python scripts/sf1_pfam_class_agreement_figure_by_identity.py [--per-pair FILE]

Writes figures/suppfig1_24_alphabets_f_by_identity.{pdf,png} and two CSVs of the numbers
drawn, ..._kappa.csv and ..._chance.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import hp_conservation_utils as hc  # noqa: E402
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402
import shrink_png  # noqa: E402
from sf1_pfam_class_agreement import ID_EDGES, MIN_COLS  # noqa: E402

PER_PAIR = Path("/Users/olga/data/pfam/sf1_pfam_pair_class_agreement.parquet")
STEM = REPO / "figures/suppfig1_24_alphabets_f_by_identity"

BINS = ["≤10%"] + [f">{lo}–{lo + 10}%" for lo in range(10, 100, 10)]
PAIRS = [479, 15928, 37085, 34512, 25168, 16340, 11277, 6584, 688, 421]
KAPPA = {  # mean kappa per bin, read off the 11-panel figure
    "protein20": [0.02, 0.11, 0.20, 0.30, 0.41, 0.51, 0.62, 0.72, 0.83, 0.95],
    "hp_thomas_dill2": [0.26, 0.37, 0.46, 0.55, 0.64, 0.71, 0.78, 0.84, 0.90, 0.97],
    "cys2": [0.03, 0.12, 0.21, 0.31, 0.42, 0.53, 0.64, 0.74, 0.83, 0.95],
}
CHANCE = {"protein20": (3, 10), "hp_thomas_dill2": (45, 58), "cys2": (90, 100)}
LARGE_BINS = BINS[1:8]  # at least 1,000 pairs each
MAX_RANGE = 3.0  # percentage points

GROUPS = {  # top to bottom in panel c
    "20 letters": ["protein20"],
    "4–18 letters": (
        "massspec18 uniprot18 hsdm17 wass14 mmseqs12 sdm12 funcgroups8 gbmr7 dayhoff6 "
        "aro_hyd_arg_chg_pol5 wwmj5 aro_hyd_chg_pol4 gbmr4 polarity4"
    ).split(),
    "2–3 letters": (
        "hp_lehninger_hpc3 hp_pbotc_1st_ed_hpc3 hp_kyte_doolittle2 hp_lehninger2 "
        "hp_lehninger_c_nonpolar2 hp_pbotc_1st_ed2 hp_thomas_dill2 hp_thomas_dill_no_c2"
    ).split(),
    "control": ["cys2"],
}
ALPHABETS = [a for names in GROUPS.values() for a in names]
GROUP_OF = {a: g for g, names in GROUPS.items() for a in names}
COLOUR = {
    "20 letters": "#000000",
    "2–3 letters": "#7B2D8E",
    "4–18 letters": "#999999",
    "control": "#555555",
}
LEGEND_INCHES = 0.09 * 4.33  # strip at the top of the page
HEADER_GREY = "#737373"  # group headers: none of the four data colours
WITH_INTERVAL = ["protein20", "hp_thomas_dill2", "cys2"]


def check(problems: list[str], what: str) -> None:
    if problems:
        raise SystemExit(f"STOP, not drawn: {what}\n  " + "\n  ".join(problems))


def load(path: Path) -> pl.DataFrame:
    t = pl.read_parquet(path).filter(pl.col("n_cols") >= MIN_COLS)
    odd = set(t["alphabet"].unique()) ^ set(ALPHABETS)
    check(sorted(odd), "alphabets missing from the table or from the groups")
    labels = dict(zip(range(10), BINS))
    # pair_id order gives the same bootstrap draws as the committed by-identity table
    return (
        t.sort("pair_id")
        .with_columns(
            # the bins of sf1_pfam_class_agreement.py: lower edge out, upper edge in
            pl.col("seqid_ali")
            .cut(ID_EDGES[1:-1], labels=[str(i) for i in range(10)], left_closed=False)
            .cast(pl.String)
            .cast(pl.Int64)
            .alias("bin"),
            (100 * pl.col("chance_agreement")).alias("chance"),
            pl.col("kappa").fill_nan(None),
        )
        .with_columns(pl.col("bin").replace_strict(labels).alias("identity_bin"))
    )


def kappa_table(t: pl.DataFrame) -> pl.DataFrame:
    """One row per alphabet and bin. Intervals: bootstrap_mean_ci, the function and
    settings (500 resamples of pairs, seed 0) behind the kappa intervals of Fig. S1."""
    rows = []
    groups = t.partition_by("alphabet", "bin", as_dict=True)
    for a in ALPHABETS:
        for i, name in enumerate(BINS):
            g = groups[a, i]
            k = g["kappa"].drop_nulls()
            lo = hi = None
            if a in WITH_INTERVAL:
                _, lo, hi = hc.bootstrap_mean_ci(k.to_numpy())
            rows.append((a, GROUP_OF[a], name, g.height, len(k), k.mean(), lo, hi))
    cols = "alphabet group identity_bin n_pairs n_pairs_with_defined_kappa mean_kappa ci_low ci_high"
    return pl.DataFrame(
        rows, schema=cols.split(), orient="row", infer_schema_length=None
    )


def chance_tables(t: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mean chance % per alphabet and bin, and per alphabet over all pairs."""
    wide = (
        t.group_by("alphabet", "identity_bin")
        .agg(pl.col("chance").mean())
        .pivot(on="identity_bin", index="alphabet", values="chance")
        .select("alphabet", *BINS)
    )
    span = pl.max_horizontal(LARGE_BINS) - pl.min_horizontal(LARGE_BINS)
    order = pl.DataFrame(
        {"alphabet": ALPHABETS, "group": [GROUP_OF[a] for a in ALPHABETS]}
    )
    wide = order.join(
        wide, on="alphabet", how="left", maintain_order="left"
    ).with_columns(span.alias("range_7"))
    overall = t.group_by("alphabet").agg(pl.col("chance").mean().alias("all"))
    chance = wide.join(
        overall, on="alphabet", how="left", maintain_order="left"
    ).select(
        "alphabet",
        "group",
        pl.col("all").alias("mean_chance_percent_all_pairs"),
        pl.col("range_7").alias("range_across_7_large_bins_percentage_points"),
    )
    return wide, chance


def check_values(kappa: pl.DataFrame, chance: pl.DataFrame) -> None:
    bad = []
    for a in ALPHABETS:
        got = kappa.filter(pl.col("alphabet") == a)
        if got["n_pairs"].to_list() != PAIRS:
            bad.append(f"{a}: pairs per bin {got['n_pairs'].to_list()}")
        for name, k, want in zip(BINS, got["mean_kappa"], KAPPA.get(a, [])):
            if abs(k - want) > 0.01:
                bad.append(f"{a} {name}: mean kappa {k:.4f}, expected {want}")
    mean = dict(chance.select("alphabet", "mean_chance_percent_all_pairs").iter_rows())
    bad += [
        f"{a}: mean chance {mean[a]:.2f}%, expected {lo} to {hi}%"
        for a, (lo, hi) in CHANCE.items()
        if not lo <= mean[a] <= hi
    ]
    check(bad, "the data do not match the 11-panel figure")


def draw(kappa: pl.DataFrame, chance: pl.DataFrame | None) -> plt.Figure:
    """Panels a-c, or only a and b, across the page, when chance is None."""
    pf.use_style()
    mpl.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6})  # fmt: skip
    height = 4.33 if chance is not None else 3.7
    fig = plt.figure(figsize=(7.09, height), layout="constrained")
    legend_bottom = 1 - LEGEND_INCHES / height
    # The legend is as wide as the left column, wider than panel a's axes. It gets the strip
    # above LEGEND_BOTTOM and stays out of the layout, which would narrow a and b to fit it.
    fig.get_layout_engine().set(rect=(0, 0, 1, legend_bottom))
    if chance is not None:
        grid = fig.add_gridspec(2, 2, width_ratios=[55, 45], height_ratios=[85, 15])
    else:
        grid = fig.add_gridspec(2, 1, height_ratios=[82, 18])
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[1, 0], sharex=a)
    x = range(10)

    # ---- a: kappa against identity, back to front
    line = {n: kappa.filter(pl.col("alphabet") == n) for n in ALPHABETS}
    for n in GROUPS["4–18 letters"]:
        a.plot(x, line[n]["mean_kappa"], color=COLOUR["4–18 letters"], lw=0.6, zorder=1)
    hp = kappa.filter(pl.col("group") == "2–3 letters")
    band = hp.group_by("identity_bin", maintain_order=True).agg(
        pl.col("mean_kappa").min().alias("lo"), pl.col("mean_kappa").max().alias("hi")
    )
    purple = COLOUR["2–3 letters"]
    a.fill_between(x, band["lo"], band["hi"], color=purple, alpha=0.25, lw=0, zorder=2)
    styles = {
        "hp_thomas_dill2": dict(color=purple, lw=1.5, marker="o", ms=3),
        "cys2": dict(color=COLOUR["control"], lw=1.0, ls="--", marker="s", ms=3, mfc="white", mew=0.7),
        "protein20": dict(color=COLOUR["20 letters"], lw=1.5, marker="o", ms=3),
    }  # fmt: skip
    for z, (n, style) in enumerate(styles.items()):
        d = line[n]
        err = [d["mean_kappa"] - d["ci_low"], d["ci_high"] - d["mean_kappa"]]
        a.errorbar(x, d["mean_kappa"], yerr=err, capsize=2, elinewidth=0.7, capthick=0.7,
                   zorder=3 + z, **style)  # fmt: skip
    a.set_ylim(0, 1)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    a.set_ylabel("Class agreement beyond chance (mean Cohen's κ)")
    a.tick_params(axis="x", labelbottom=False)
    bar = Line2D([], [], color="black", ls="", marker="|", ms=6, mew=0.7)
    cap = Line2D([], [], color="black", ls="", marker="_", ms=3, mew=0.7)
    handles = [
        (Line2D([], [], **styles["protein20"]), "20 amino acids (protein20)"),
        (Line2D([], [], **styles["hp_thomas_dill2"]), "HP alphabet hp_thomas_dill2"),
        (Patch(color=purple, alpha=0.25, lw=0), "range of the 8 HP alphabets (2–3 letters)"),
        (Line2D([], [], color=COLOUR["4–18 letters"], lw=0.6), "14 other reduced alphabets (4–18 letters)"),
        (Line2D([], [], **styles["cys2"]), "control: cysteine against the rest (cys2)"),
        ((bar, cap), "error bar: 95% interval from resampling pairs"),
    ]  # fmt: skip
    legend = a.legend(
        [h for h, _ in handles],
        [text for _, text in handles],
        handler_map={tuple: CappedBar()},
        loc="upper left",
        bbox_to_anchor=(0.022, 0.993),
        bbox_transform=fig.transFigure,
        ncols=2,
        frameon=False,
        borderaxespad=0,
        handlelength=2.2,
        columnspacing=1.2,
    )
    legend.set_in_layout(False)

    # ---- b: pairs per bin
    n = line["protein20"]["n_pairs"].to_list()
    b.bar(x, n, width=0.7, facecolor="white", edgecolor="black", lw=0.6)
    b.set_yscale("log")
    b.set_ylim(100, 100_000)
    b.set_yticks([100, 1000, 10_000, 100_000], ["100", "1,000", "10,000", "100,000"])
    b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_ylabel("Pairs (n)")
    for i, v in enumerate(n):
        b.annotate(f"{v:,}", (i, v), xytext=(0, 1), textcoords="offset points",
                   ha="center", va="bottom", fontsize=6)  # fmt: skip
    b.set_xticks(x, BINS, rotation=45, ha="right", rotation_mode="anchor")
    b.set_xlabel("Sequence identity of the pair")
    a.set_xlim(-0.5, 9.5)

    if chance is None:
        letters(fig, a, b, None, legend_bottom)
        check_text(fig, b)
        return fig

    # ---- c: chance agreement per alphabet
    c = fig.add_subplot(grid[:, 1])
    y, ticks = 0.0, []
    pad = mpl.rcParams["ytick.major.pad"]
    mean = dict(chance.select("alphabet", "mean_chance_percent_all_pairs").iter_rows())
    for group, names in GROUPS.items():
        c.annotate(group, (0, y), xytext=(-pad, 0), textcoords="offset points", ha="right",
                   va="center", fontsize=6, style="italic", color=HEADER_GREY)  # fmt: skip
        for name in names:
            y += 1
            ticks.append(y)
            c.plot([mean[name]] * 2, [y - 0.3, y + 0.3], color=COLOUR[group], lw=1.2,
                   solid_capstyle="butt")  # fmt: skip
            c.annotate(f"{mean[name]:.0f}%", (mean[name], y), xytext=(2.5, 0), fontsize=6,
                       textcoords="offset points", ha="left", va="center_baseline")  # fmt: skip
        y += 1.2
    c.set_ylim(ticks[-1] + 0.8, -0.6)
    c.set_yticks(ticks, ALPHABETS)
    c.tick_params(axis="y", length=0)
    c.spines["left"].set_visible(False)
    for text in c.get_yticklabels():
        if text.get_text() == "hp_thomas_dill2":
            text.set_fontweight("bold")
    c.set_xlim(0, 110)
    c.set_xticks([0, 25, 50, 75, 100])
    c.set_xlabel("Same class expected by chance (%),\nmean over all 148,482 pairs")
    c.set_title("Chance agreement is set by the alphabet", fontsize=7)
    letters(fig, a, b, c, legend_bottom)
    check_text(fig, b)
    return fig


class CappedBar(mpl.legend_handler.HandlerTuple):
    """Legend handle for the error bar: a short vertical line with a cap at each end."""

    def create_artists(self, legend, handles, x0, y0, width, height, fontsize, trans):
        x, half = x0 + width / 2, 1.5
        lo, hi = y0 - 0.5, y0 + height + 0.5
        segments = [([x, x], [lo, hi]), ([x - half, x + half], [lo] * 2), ([x - half, x + half], [hi] * 2)]  # fmt: skip
        return [
            Line2D(u, v, color="black", lw=0.7, transform=trans) for u, v in segments
        ]


def letters(fig, a, b, c, legend_bottom: float) -> None:
    """Panel letters at the left edge of each panel, level with the panel's top."""
    fig.canvas.draw()  # runs the constrained layout
    fig.set_layout_engine("none")  # keep it: the letters must not move the panels
    at = {"a": (0.004, 0.993), "b": (0.004, b.get_position().y1 + 0.03)}
    if c is not None:
        left = c.get_tightbbox().transformed(fig.transFigure.inverted()).x0
        at["c"] = (left, legend_bottom)
    for k, (x, y) in at.items():
        fig.text(x, y, k, fontsize=8, fontweight="bold", ha="left", va="top")


def check_text(fig, b) -> None:
    """Stop if two texts overlap. The slanted bin labels are measured on their own: their
    upright bounding boxes overlap even when the labels are well apart."""
    bin_labels = b.get_xticklabels()
    step = b.transData.transform((1, 100))[0] - b.transData.transform((0, 100))[0]
    between = step * 0.5**0.5  # distance between two 45 degree baselines, pixels
    tall = bin_labels[0].get_fontsize() * fig.dpi / 72
    check(
        [] if between > tall else [f"{between:.1f} < {tall:.1f} px"],
        "bin labels overlap",
    )
    b.tick_params(axis="x", labelbottom=False)
    s1.assert_no_text_collisions(fig)
    b.tick_params(axis="x", labelbottom=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-pair", type=Path, default=PER_PAIR)
    t = load(p.parse_args().per_pair)
    kappa = kappa_table(t)
    wide, chance = chance_tables(t)
    check_values(kappa, chance)
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=250, float_precision=2):
        print("Mean chance agreement (%) over every pair in the bin:")
        print(wide.drop("group"))
    over = wide.filter((pl.col("alphabet") != "cys2") & (pl.col("range_7") > MAX_RANGE))
    check(
        [f"{r['alphabet']}: {r['range_7']:.2f}" for r in over.iter_rows(named=True)],
        f"chance changes by more than {MAX_RANGE:g} points across the 7 large bins",
    )
    cys2 = kappa.filter(pl.col("alphabet") == "cys2")["n_pairs_with_defined_kappa"]
    print("cys2 pairs with a defined kappa, per bin:", cys2.to_list())
    fig = draw(kappa, chance)
    kappa.write_csv(f"{STEM}_kappa.csv")
    chance.write_csv(f"{STEM}_chance.csv")
    with mpl.rc_context({"savefig.bbox": "standard"}):  # the style's 'tight' would crop
        fig.savefig(f"{STEM}.pdf")
        fig.savefig(f"{STEM}.png", dpi=300)
    png = Path(f"{STEM}.png")
    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)
    print(f"wrote {STEM}.pdf, .png, _kappa.csv, _chance.csv")


if __name__ == "__main__":
    main()
