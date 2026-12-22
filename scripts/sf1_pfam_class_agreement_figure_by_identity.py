#!/usr/bin/env python3
"""Class agreement against sequence identity in one figure, in place of 11 small plots.

a: mean Cohen's kappa in ten bins of sequence identity.
b: number of pairs in each bin.
c: each alphabet's mean kappa minus that of the 20 amino acids, in the same bins.
d: mean kappa against the class agreement expected by chance, pairs at >20-30% identity.

Replaces the layout of draw_by_identity in sf1_pfam_class_agreement_figure.py, which stays
as it is. Pairs are Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions.

Input: the per-pair table, one row per pair and alphabet, from

    python scripts/sf1_pfam_class_agreement.py pairs --workers 8 \
        --pairs /Users/olga/data/pfam/230_pfam_seed_pair_alignments.parquet \
        --out /Users/olga/data/pfam/sf1_pfam_pair_class_agreement.parquet

The script stops before drawing if the counts, kappa or chance values are not the expected
ones, or if chance agreement changes with identity by more than 3 percentage points. Two
titles and one legend entry are chosen by rules on the numbers (choose_texts).

kappa is averaged over the pairs where it is defined (chance below 100%), the rule of
sf1_pfam_class_agreement.py. Only cys2 has pairs where it is not. Chance agreement is
averaged over every pair, those included.

    python scripts/sf1_pfam_class_agreement_figure_by_identity.py [--per-pair FILE]

Writes figures/suppfig1_24_alphabets_f_by_identity.{pdf,png} and the numbers drawn:
_kappa.csv (a, b), _gap.csv (c), _scatter.csv (d). It also writes _chance.csv, which this
figure does not draw: Supplementary Fig. 1 b (plot_suppfig1_24.py --sf1) reads it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import plot_suppfig1_24 as s1  # noqa: E402
import pubfig as pf  # noqa: E402
import shrink_png  # noqa: E402
from sf1_pfam_class_agreement import ID_EDGES, MIN_COLS  # noqa: E402

PER_PAIR = Path("/Users/olga/data/pfam/sf1_pfam_pair_class_agreement.parquet")
STEM = REPO / "figures/suppfig1_24_alphabets_f_by_identity"

# Text on the figure. Where there are two versions, choose_texts() picks one by the numbers.
TITLE_A = "HP alphabets agree beyond chance\nmore than the 20 amino acids"
TITLE_A_ELSE = "Class agreement beyond chance,\nby identity"
TITLE_C = "The gain holds to 50% identity,\nthen closes"
TITLE_C_ELSE = "Gain over the 20 amino acids"
TITLE_D = "Chance agreement and κ\nat >20–30% identity"
LEGEND_HP_LINE = "hp_thomas_dill2, highest of the 8 HP"
LEGEND_HP_LINE_ELSE = "HP alphabet hp_thomas_dill2"

BINS = ["≤10%"] + [f">{lo}–{lo + 10}%" for lo in range(10, 100, 10)]
PAIRS = [479, 15928, 37085, 34512, 25168, 16340, 11277, 6584, 688, 421]
KAPPA = {  # mean kappa per bin, read off the 11-panel figure
    "protein20": [0.02, 0.11, 0.20, 0.30, 0.41, 0.51, 0.62, 0.72, 0.83, 0.95],
    "hp_thomas_dill2": [0.26, 0.37, 0.46, 0.55, 0.64, 0.71, 0.78, 0.84, 0.90, 0.97],
    "cys2": [0.03, 0.12, 0.21, 0.31, 0.42, 0.53, 0.64, 0.74, 0.83, 0.95],
    "gbmr4": [0.21, 0.32, 0.43, 0.53, 0.62, 0.70, 0.77, 0.84, 0.89, 0.97],
    "gbmr7": [0.07, 0.17, 0.26, 0.36, 0.46, 0.55, 0.64, 0.74, 0.83, 0.96],
}
CHANCE = {"protein20": (3, 10), "hp_thomas_dill2": (45, 58), "cys2": (90, 100)}
LARGE_BINS = BINS[1:8]  # at least 1,000 pairs each
MAX_RANGE = 3.0  # percentage points

MIDPOINTS = [5 + 10 * i for i in range(10)]
D_BIN = 2  # panel d: the >20-30% bin
N_BOOT = 1000

GROUPS = {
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
HP, OTHERS = GROUPS["2–3 letters"], GROUPS["4–18 letters"]
TD = "hp_thomas_dill2"
FIG1_HP = "hp_lehninger2"  # the HP alphabet of Figure 1, in its pink (hpc in docs/figure1/figure.py)
FIG1_PINK = "#CC79A7"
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


def interval(resampled_means: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(resampled_means, [2.5, 97.5])
    return float(lo), float(hi)


def resampled(rng, *values: np.ndarray) -> np.ndarray:
    """Means of N_BOOT resamples of the pairs, one row per array; the arrays share draws."""
    n = len(values[0])
    out = np.empty((len(values), N_BOOT))
    for i in range(N_BOOT):
        draw_i = rng.integers(0, n, n)
        out[:, i] = [v[draw_i].mean() for v in values]
    return out


def kappa_and_gap(t: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mean kappa, and its difference from protein20's, per alphabet and bin.

    One random generator (seed 0) makes every resample, bin by bin: in each bin first the
    hp_thomas_dill2 - protein20 difference, over the same resampled pairs, then the means
    of protein20, hp_thomas_dill2 and cys2, each on its own.
    """
    groups = t.partition_by("alphabet", "bin", as_dict=True)
    rng = np.random.default_rng(0)
    ci, gap_ci = {}, {}
    for i in range(10):
        td, p20 = groups[TD, i], groups["protein20", i]
        check(
            [] if td["pair_id"].equals(p20["pair_id"]) else [BINS[i]],
            "hp_thomas_dill2 and protein20 rows are not the same pairs",
        )
        both = resampled(rng, td["kappa"].to_numpy(), p20["kappa"].to_numpy())
        gap_ci[i] = interval(both[0] - both[1])
        for a in WITH_INTERVAL:
            k = groups[a, i]["kappa"].drop_nulls().to_numpy()
            ci[a, i] = interval(resampled(rng, k)[0])
    rows, gaps = [], []
    for a in ALPHABETS:
        for i, name in enumerate(BINS):
            g = groups[a, i]
            mean, p20 = g["kappa"].mean(), groups["protein20", i]["kappa"].mean()
            n_defined = g["kappa"].drop_nulls().len()
            lo, hi = ci.get((a, i), (None, None))
            rows.append((a, GROUP_OF[a], name, g.height, n_defined, mean, lo, hi))
            lo, hi = gap_ci[i] if a == TD else (None, None)
            gaps.append((a, GROUP_OF[a], name, MIDPOINTS[i], mean - p20, lo, hi))
    kappa = "alphabet group identity_bin n_pairs n_pairs_with_defined_kappa mean_kappa ci_low ci_high"
    gap = "alphabet group identity_bin bin_midpoint gap ci_low ci_high"
    return tuple(
        pl.DataFrame(r, schema=c.split(), orient="row", infer_schema_length=None)
        for r, c in ((rows, kappa), (gaps, gap))
    )


def scatter_table(t: pl.DataFrame) -> pl.DataFrame:
    """Panel d: per alphabet, over the pairs of the >20-30% bin only."""
    order = pl.DataFrame(
        {"alphabet": ALPHABETS, "group": [GROUP_OF[a] for a in ALPHABETS]}
    )
    values = (
        t.filter(pl.col("bin") == D_BIN)
        .group_by("alphabet")
        .agg(
            pl.col("kappa").count().alias("n_pairs_with_defined_kappa"),
            pl.col("chance").mean().alias("mean_chance_percent"),
            pl.col("kappa").mean().alias("mean_kappa"),
        )
    )
    return order.join(values, on="alphabet", how="left", maintain_order="left")


def by_alphabet(table: pl.DataFrame, column: str) -> dict[str, np.ndarray]:
    return {
        a: table.filter(pl.col("alphabet") == a)[column].to_numpy() for a in ALPHABETS
    }


def choose_texts(kappa: pl.DataFrame, gap: pl.DataFrame) -> dict:
    """The titles, legend entry and panel a labels that the numbers decide."""
    k, g = by_alphabet(kappa, "mean_kappa"), by_alphabet(gap, "gap")[TD]
    hp = np.array([k[a] for a in HP])
    low, high = hp.min(axis=0), hp.max(axis=0)
    check([] if (g > 0).all() else [str(g)], "the hp_thomas_dill2 gap is not above 0")

    margin = low - k["protein20"]
    title_a = TITLE_A if (margin >= 0.01).all() else TITLE_A_ELSE
    print("band low minus protein20:", margin.round(4), "->", repr(title_a))
    print("  bins below 0.01:", [b for b, m in zip(BINS, margin) if m < 0.01])

    spread = g[:5].max() - g[:5].min()
    title_c = TITLE_C if spread <= 0.05 and g[-1] < 0.05 else TITLE_C_ELSE
    print("hp_thomas_dill2 gaps:", g.round(4))
    print(f"  spread of the first 5: {spread:.4f}; last: {g[-1]:.4f} -> {title_c!r}")

    n_top = int((k[TD] == high).sum())
    legend = LEGEND_HP_LINE if n_top == 10 else LEGEND_HP_LINE_ELSE
    print(f"hp_thomas_dill2 is the highest HP alphabet in {n_top} of 10 bins; "
          f"largest shortfall {(high - k[TD]).max():.6f} -> {legend!r}")  # fmt: skip

    reach = {a: int((k[a] >= low).sum()) for a in OTHERS}
    print("bins at or above band low:", reach)
    labelled = [a for a, n in reach.items() if n >= 5]
    check(
        [f"{a}: {n}" for a, n in reach.items()] if len(labelled) > 2 else [],
        "3 or more of the 14 others reach the HP band",
    )
    return dict(title_a=title_a, title_c=title_c, legend=legend, labelled=labelled)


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


STYLES = {
    TD: dict(color=COLOUR["2–3 letters"], lw=1.5, marker="o", ms=3),
    FIG1_HP: dict(color=FIG1_PINK, lw=1.5, marker="o", ms=3),
    "cys2": dict(color=COLOUR["control"], lw=1.0, ls="--", marker="s", ms=3, mfc="white", mew=0.7),
    "protein20": dict(color=COLOUR["20 letters"], lw=1.5, marker="o", ms=3),
}  # fmt: skip
CAPS = dict(capsize=2, elinewidth=0.7, capthick=0.7)
# Panel d labels: offset from the point (pt), horizontal alignment.
D_LABELS = {
    "protein20": ((1, -18), "left"),
    "dayhoff6": ((-6, 19), "center"),
    "gbmr7": ((3, -17), "left"),
    "gbmr4": ((-10, 10), "right"),
    TD: ((0, 14), "center"),
    "cys2": ((-5, 13), "right"),
}


def draw(
    kappa: pl.DataFrame, gap: pl.DataFrame, scatter: pl.DataFrame, texts: dict
) -> plt.Figure:
    pf.use_style()
    mpl.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6})  # fmt: skip
    fig = plt.figure(figsize=(7.09, 5.8), layout="constrained")
    # a, b and c are stacked on one identity axis; its numbers and title are under c.
    grid = fig.add_gridspec(3, 2, width_ratios=[62, 38], height_ratios=[45, 13, 42])
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[1, 0], sharex=a)
    c = fig.add_subplot(grid[2, 0], sharex=a)
    d = fig.add_subplot(grid[:, 1])
    draw_lines(a, kappa, "mean_kappa")
    draw_lines(c, gap, "gap")

    # ---- a: kappa against identity
    a.set_ylim(0, 1)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    a.set_ylabel("Class agreement beyond chance\n(mean Cohen's κ)")
    a.set_title(texts["title_a"], loc="left")
    grey = COLOUR["4–18 letters"]
    for name, y_text in zip(texts["labelled"], (0.10, 0.04)):
        at = (MIDPOINTS[D_BIN], by_alphabet(kappa, "mean_kappa")[name][D_BIN])
        a.plot(*at, "o", ms=3, color=grey, zorder=6)
        a.annotate(name, xy=at, xytext=(40, y_text), ha="left", va="center", color=grey,
                   arrowprops=dict(arrowstyle="-", color=grey, lw=0.5))  # fmt: skip

    # ---- b: pairs per bin
    n = by_alphabet(kappa, "n_pairs")["protein20"]
    b.bar(MIDPOINTS, n, width=9, facecolor="white", edgecolor="black", lw=0.6)
    b.set_yscale("log")
    b.set_ylim(100, 100_000)
    b.set_yticks([100, 1000, 10_000, 100_000], ["100", "1,000", "10,000", "100,000"])
    b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_ylabel("Pairs (n)")
    for x, v in zip(MIDPOINTS, n):
        b.annotate(f"{v:,}", (x, v), xytext=(0, 1), textcoords="offset points",
                   ha="center", va="bottom")  # fmt: skip

    # ---- c: gain over the 20 amino acids
    values = gap.select(pl.concat_list("gap", "ci_low", "ci_high").explode())
    outside = values.filter((pl.col("gap") < -0.05) | (pl.col("gap") > 0.30))
    check([str(outside)] if outside.height else [], "a gap is outside panel c's axis")
    c.set_ylim(-0.05, 0.30)
    c.set_yticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    c.set_ylabel("κ minus κ of the 20 amino acids")
    c.set_title(texts["title_c"], loc="left")
    c.set_xlim(0, 100)
    c.set_xticks(range(0, 101, 20))
    c.set_xlabel("Sequence identity (%), 10-point bins")
    for ax in (a, b):
        ax.tick_params(axis="x", labelbottom=False)

    # ---- d: chance agreement against kappa
    points = {r["alphabet"]: (r["mean_chance_percent"], r["mean_kappa"])
              for r in scatter.iter_rows(named=True)}  # fmt: skip
    for name, (x, y) in points.items():
        open_square = dict(marker="s", mfc="white", mew=0.7) if name == "cys2" else {}
        d.plot(x, y, **{"marker": "o", "ms": 4, "mew": 0, "ls": "",
                        "color": FIG1_PINK if name == FIG1_HP else COLOUR[GROUP_OF[name]],
                        "zorder": 4 if name in ("protein20", FIG1_HP) else 3} | open_square)  # fmt: skip
    for name, (offset, ha) in D_LABELS.items():
        ink = COLOUR[GROUP_OF[name]]
        d.annotate(name, xy=points[name], xytext=offset, textcoords="offset points",
                   ha=ha, color=ink, arrowprops=dict(arrowstyle="-", lw=0.5, color=ink))  # fmt: skip
    hp = np.array([points[name] for name in HP])
    d.annotate("8 HP alphabets", (hp[:, 0].mean(), hp[:, 1].min()), xytext=(0, -14),
               textcoords="offset points", ha="center", va="top",
               color=COLOUR["2–3 letters"])  # fmt: skip
    d.set_xlim(0, 100)
    d.set_xticks([0, 25, 50, 75, 100])
    d.set_ylim(0, 0.6)
    d.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    d.set_xlabel("Same class expected by chance (%)")
    d.set_ylabel("Mean Cohen's κ at >20–30% identity")
    d.set_title(TITLE_D, loc="left")

    # ---- legend and panel letters
    entries = [  # filled column by column: 3, 2 and 2 entries
        (Line2D([], [], **STYLES["protein20"]), "20 amino acids (protein20)"),
        (Line2D([], [], color=grey, lw=0.6), "14 other reduced alphabets (4–18 letters)"),
        (Line2D([], [], **STYLES[TD]), texts["legend"]),
        (Line2D([], [], **STYLES[FIG1_HP]), "HP alphabet of Fig. 1, hp_lehninger2 (no interval drawn)"),
        (Line2D([], [], **STYLES["cys2"]), "control: cysteine vs rest (cys2)"),
        (Patch(color=COLOUR["2–3 letters"], alpha=0.25, lw=0), "range of the 8 HP alphabets (2–3 letters)"),
        ((Line2D([], []),), "error bar: 95% interval from resampling pairs"),
    ]  # fmt: skip
    fig.legend(
        handles=[h for h, _ in entries],
        labels=[text for _, text in entries],
        handler_map={tuple: CappedBar()},
        loc="outside upper center",
        ncols=3,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )
    for ax, letter in zip((a, b, c, d), "abcd"):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-26, 4),
                    textcoords="offset points", va="bottom", fontweight="bold",
                    fontsize=8)  # fmt: skip
    s1.assert_no_text_collisions(fig)
    return fig


def draw_lines(ax, table: pl.DataFrame, column: str) -> None:
    """The marks panels a and c share, back to front. In c, protein20 is the line at 0 and
    only hp_thomas_dill2 has error bars."""
    v = by_alphabet(table, column)
    lo, hi = by_alphabet(table, "ci_low"), by_alphabet(table, "ci_high")
    for name in OTHERS:
        ax.plot(MIDPOINTS, v[name], color=COLOUR["4–18 letters"], lw=0.6, zorder=1)
    hp = np.array([v[name] for name in HP])
    ax.fill_between(MIDPOINTS, hp.min(axis=0), hp.max(axis=0), color=COLOUR["2–3 letters"],
                    alpha=0.25, lw=0, zorder=2)  # fmt: skip
    for z, (name, style) in enumerate(STYLES.items(), start=3):
        if column == "gap" and name == "protein20":
            style = {**style, "marker": ""}
        y, err = v[name], None
        if not np.isnan(lo[name].astype(float)).any():
            err = np.array([y - lo[name], hi[name] - y], dtype=float)
            check([] if (err >= 0).all() else [name], "an interval leaves out its mean")
        ax.errorbar(MIDPOINTS, y, yerr=err, zorder=z, **CAPS, **style)


class CappedBar(mpl.legend_handler.HandlerTuple):
    """Legend handle for the error bar: a short vertical line with a cap at each end."""

    def create_artists(self, legend, handles, x0, y0, width, height, fontsize, trans):
        x, half = x0 + width / 2, 1.5
        lo, hi = y0 - 0.5, y0 + height + 0.5
        segments = [([x, x], [lo, hi]), ([x - half, x + half], [lo] * 2), ([x - half, x + half], [hi] * 2)]  # fmt: skip
        return [
            Line2D(u, v, color="black", lw=0.7, transform=trans) for u, v in segments
        ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-pair", type=Path, default=PER_PAIR)
    t = load(p.parse_args().per_pair)
    kappa, gap = kappa_and_gap(t)
    scatter = scatter_table(t)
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
    fig = draw(kappa, gap, scatter, choose_texts(kappa, gap))
    tables = {"kappa": kappa, "gap": gap, "scatter": scatter, "chance": chance}
    for name, table in tables.items():
        table.write_csv(f"{STEM}_{name}.csv")
    with mpl.rc_context({"savefig.bbox": "standard"}):  # the style's 'tight' would crop
        fig.savefig(f"{STEM}.pdf")
        fig.savefig(f"{STEM}.png", dpi=300)
    png = Path(f"{STEM}.png")
    small = shrink_png.shrink_png_bytes(png.read_bytes())
    if small is not None:
        png.write_bytes(small)
    print(f"wrote {STEM}.pdf, .png, and _" + ".csv, _".join(tables) + ".csv")


if __name__ == "__main__":
    main()
