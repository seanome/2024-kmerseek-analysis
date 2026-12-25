#!/usr/bin/env python3
"""Class agreement (drawn as Figure 1b-c before Figure 1 v15) in Pfam seed pairs against the pair's sequence identity.

b: mean Cohen's kappa over pairs, one line per alphabet.
c: percent of aligned positions in the same class, observed and expected by chance,
   for protein20, hp_lehninger2, dayhoff6 and cys2.

Inputs, all read as they are, none recomputed:

* tables/sf1_pfam_class_agreement_by_identity.csv: bin means for 24 alphabets, written
  by scripts/sf1_pfam_class_agreement.py summarise (Sherlock job 56446214).
* tables/sf1_ced9_bcl2_pfam_pair.csv: CED-9 (C. elegans) vs BCL2 (human), both aligned
  to the whole Pfam Bcl-2 domain model PF00452, scored the same way.
* notebook 230's per-pair table (--per-pair): each pair's kappa and observed share, used
  only for the hp_lehninger2 bars from the 25th to the 75th percentile. Its hp_lehninger2
  rows equal the 24-alphabet per-pair table (sf1_pfam_class_agreement.py --check-19);
  this script stops unless its pair count and means equal the CSV in every bin.

Bins are 10 points of identity. Each bin leaves out its lower edge and includes its
upper edge; the first bin starts at 0% and the last ends at 100%
(polars cut, left_closed=False, as in sf1_pfam_class_agreement.py).

    python scripts/fig1bc_pfam_identity.py
    # v4, with the band of random two-class alphabets
    python scripts/fig1bc_pfam_identity.py --control tables/random_two_class_summary.tsv \
        --stem figures/sf1_pfam_class_agreement_vs_identity_v4

cys2 is averaged over the pairs with a cysteine at an aligned position (n_kappa_defined in
the .tsv), which are fewer than the pair counts in the bars.

Writes figures/sf1_pfam_class_agreement_vs_identity_v3.{pdf,svg,png}, a .tsv of every
plotted bin value, and a _ced9_bcl2.tsv of the star values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import plot_suppfig1_24 as s1
import pubfig as pf

BY_ID = REPO / "tables/sf1_pfam_class_agreement_by_identity.csv"
PAIR = REPO / "tables/sf1_ced9_bcl2_pfam_pair.csv"
PER_PAIR = Path("/Users/olga/data/pfam/230_pfam_seed_pair_class_agreement.parquet")
STEM = REPO / "figures/sf1_pfam_class_agreement_vs_identity_v3"

ID_BREAKS = [i / 10 for i in range(1, 10)]  # same bins as sf1_pfam_class_agreement.py
MIN_COLS = 50
THIN_BIN = 1000  # bins with fewer pairs get an open point

# Figure 1 colours (docs/figure1/figure.py at fe176b4); one meaning each.
INK = {
    "protein20": "#152d40",
    "dayhoff6": "#009E73",
    "hp_lehninger2": "#CC79A7",
    "cys2": "#D55E00",
}
HP_TINT = "#E8BCD6"  # the other 7 HP alphabets: a light tint of #CC79A7
OTHER_GREY = "#C8C8C8"  # the other 13 alphabets
BAR_GREY = "#999999"  # pair counts
HIGHLIGHT = ["protein20", "dayhoff6", "hp_lehninger2", "cys2"]
SPREAD = "hp_lehninger2"
LW, MS = 1.2, 2.6
# Random two-class alphabet control (scripts/fig1bc_random_two_class.py), drawn only
# with --control: light grey fill = 2.5th to 97.5th percentile over 200 alphabets, drawn
# under every line so it never crosses them; long dashes = median. Long dashes, so the median is not read as the short-dash chance line.
CONTROL_INK = "#555555"
CONTROL_DASH = (0, (6, 2))
CONTROL_FILL = "#E6E6E6"  # lighter than OTHER_GREY, so the 13 grey lines stay visible on it
CONTROL_LABEL = (
    "200 random two-class alphabets with class sizes like hp_lehninger2\n"
    "(shaded: middle 95%; dashed: median)"
)


def load(by_id_path: Path, pair_path: Path, per_pair_path: Path):
    by_id = pl.read_csv(by_id_path).filter(pl.col("identity_bin") != "all")
    by_id = by_id.sort("alphabet", "mean_identity")
    s1.check(by_id.height == 240, f"expected 24 x 10 rows, got {by_id.height}")
    pair = pl.read_csv(pair_path)
    s1.check(pair.height == 24, "CED-9 vs BCL2 table needs 24 rows")

    per = (
        pl.scan_parquet(per_pair_path)
        .filter(pl.col("alphabet") == SPREAD, pl.col("n_cols") >= MIN_COLS)
        .select("seqid_ali", "kappa", "agree")
        .collect()
        .with_columns(
            pl.col("seqid_ali")
            .cut(ID_BREAKS, left_closed=False)
            .cast(pl.String)
            .alias("identity_bin")
        )
    )
    s1.check(
        per["kappa"].is_nan().sum() == 0, "hp_lehninger2 kappa undefined somewhere"
    )
    spread = per.group_by("identity_bin").agg(
        pl.len().alias("n"),
        pl.col("kappa").mean().alias("kappa_mean"),
        pl.col("agree").mean().alias("agree_mean"),
        pl.col("kappa").quantile(0.25, "linear").alias("kappa_p25"),
        pl.col("kappa").quantile(0.75, "linear").alias("kappa_p75"),
        pl.col("agree").quantile(0.25, "linear").alias("observed_p25"),
        pl.col("agree").quantile(0.75, "linear").alias("observed_p75"),
    )
    # the per-pair rows must be the pairs the CSV averaged
    j = by_id.filter(pl.col("alphabet") == SPREAD).join(
        spread, on="identity_bin", how="full", coalesce=True
    )
    # null counts and means are skipped by all() and max(), so count the bins first
    s1.check(
        spread.height == 10 and j.height == 10,
        f"bins differ between CSV and per-pair table: {j}",
    )
    s1.check((j["n"] == j["n_pairs"]).all(), "pair counts differ from the CSV")
    s1.check((j["n"] == j["n_kappa_defined"]).all(), "hp_lehninger2 kappa undefined")
    for a, b in (("kappa_mean", "kappa"), ("agree_mean", "observed_agreement")):
        worst = float((j[a] - j[b]).abs().max())
        s1.check(worst < 1e-9, f"{a} differs from the CSV by {worst}")
    spread = spread.drop("n", "kappa_mean", "agree_mean").with_columns(
        pl.lit(SPREAD).alias("alphabet")
    )
    return by_id, pair, spread


def value_table(by_id: pl.DataFrame, spread: pl.DataFrame) -> pl.DataFrame:
    t = by_id.join(spread, on=["alphabet", "identity_bin"], how="left").select(
        "alphabet",
        "identity_bin",
        pl.col("mean_identity").alias("mean_identity_share"),
        "n_pairs",
        "n_kappa_defined",
        pl.col("kappa").alias("mean_kappa"),
        pl.col("observed_agreement").alias("mean_observed_share"),
        pl.col("chance_agreement").alias("mean_chance_share"),
        "kappa_p25",
        "kappa_p75",
        pl.col("observed_p25").alias("observed_share_p25"),
        pl.col("observed_p75").alias("observed_share_p75"),
    )
    return t.sort("alphabet", "mean_identity_share")


def _points(ax, x, y, n, colour, zorder):
    """Filled points, or open points for bins with fewer than THIN_BIN pairs."""
    thin = np.asarray(n) < THIN_BIN
    x, y = np.asarray(x), np.asarray(y)
    ax.plot(x[~thin], y[~thin], ls="", marker="o", ms=MS, color=colour, zorder=zorder, clip_on=False)
    ax.plot(
        x[thin],
        y[thin],
        ls="",
        marker="o",
        ms=MS,
        mfc="white",
        mec=colour,
        mew=0.8,
        zorder=zorder,
        clip_on=False,
    )
    return set(np.asarray(n)[thin].tolist())


def _stars(ax, pair: pl.DataFrame, col: str, scale: float) -> None:
    x = 100 * float(pair["seqid_ali"][0])
    for n in HIGHLIGHT:
        v = scale * float(pair.filter(pl.col("alphabet") == n)[col][0])
        ax.plot(
            x, v, ls="", marker="*", ms=8, mfc=INK[n], mec="white", mew=0.4, zorder=7
        )


def _band(ax, band: pl.DataFrame, lo: str, hi: str, mid: str) -> None:
    """The random-alphabet control: light fill from lo to hi, long dashes at mid."""
    x = 100 * band["mean_identity_share"].to_numpy()
    ax.fill_between(
        x,
        band[lo].to_numpy(),
        band[hi].to_numpy(),
        facecolor=CONTROL_FILL,
        lw=0,
        zorder=0.5,
    )
    ax.plot(x, band[mid].to_numpy(), color=CONTROL_INK, lw=0.8, ls=CONTROL_DASH)


def draw(
    t: pl.DataFrame, pair: pl.DataFrame, stem: Path, band: pl.DataFrame | None = None
) -> dict:
    checks: dict = {}
    names = t["alphabet"].unique().sort().to_list()
    hp = [n for n in names if n.startswith("hp_")]
    s1.check(len(hp) == 8, f"expected 8 HP alphabets, got {hp}")
    grey = [n for n in names if n not in hp and n not in INK]
    s1.check(len(grey) == 13, f"expected 13 other alphabets, got {grey}")

    def rows(n):
        return t.filter(pl.col("alphabet") == n).sort("mean_identity_share")

    pf.use_style()
    # the control adds a two-line legend entry; 4 mm more on top keeps the header clear
    extra_mm = 4.0 if band is not None else 0.0
    w_mm, h_mm = pf.TWO_COLUMN_MM, 108.0 + extra_mm
    bottom_mm, nh_mm, gap_mm, ph_mm = 10.0, 15.0, 3.0, 55.0
    main_y = bottom_mm + nh_mm + gap_mm
    fig = plt.figure(figsize=(w_mm * pf.MM, h_mm * pf.MM))
    fig.set_layout_engine(None)
    pos = {"b": (14.0, 72.0), "c": (106.0, 72.0)}
    axs = {
        k: fig.add_axes([x / w_mm, main_y / h_mm, w / w_mm, ph_mm / h_mm])
        for k, (x, w) in pos.items()
    }
    nax = fig.add_axes(
        [pos["b"][0] / w_mm, bottom_mm / h_mm, pos["b"][1] / w_mm, nh_mm / h_mm]
    )

    # b: kappa, every alphabet; context first, highlight last
    ax = axs["b"]
    for n in grey:
        g = rows(n)
        ax.plot(
            100 * g["mean_identity_share"],
            g["mean_kappa"],
            color=OTHER_GREY,
            lw=0.6,
            zorder=1,
        )
    for n in hp:
        if n == SPREAD:
            continue
        g = rows(n)
        ax.plot(
            100 * g["mean_identity_share"],
            g["mean_kappa"],
            color=HP_TINT,
            lw=0.7,
            zorder=2,
        )
    if band is not None:
        _band(ax, band, "kappa_p2_5", "kappa_p97_5", "kappa_median")
    open_bins = {}
    for n in HIGHLIGHT:
        g = rows(n)
        x = 100 * g["mean_identity_share"]
        if n == SPREAD:
            ax.vlines(x, g["kappa_p25"], g["kappa_p75"], color=INK[n], lw=0.8, zorder=3)
        ax.plot(x, g["mean_kappa"], color=INK[n], lw=LW, zorder=4)
        open_bins[n] = _points(ax, x, g["mean_kappa"], g["n_pairs"], INK[n], 5)
    checks["open_bins"] = open_bins
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.05, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("κ, mean over pairs")
    _stars(ax, pair, "kappa", 1.0)
    top = max(
        float(pair.filter(pl.col("alphabet") == n)["kappa"][0]) for n in HIGHLIGHT
    )
    xs = 100 * float(pair["seqid_ali"][0])
    ax.annotate(
        "CED-9 vs BCL2",
        xy=(xs, top + 0.03),
        xytext=(xs, top + 0.2),
        ha="center",
        va="bottom",
        fontsize=6,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.6,
            "color": "black",
            "mutation_scale": 5,
            "shrinkA": 0.5,
            "shrinkB": 0.5,
        },
    )

    # c: same-class share, observed and by chance, the four highlighted alphabets
    ax = axs["c"]
    if band is not None:
        _band(
            ax, band, "observed_pct_p2_5", "observed_pct_p97_5", "observed_pct_median"
        )
    for n in HIGHLIGHT:
        g = rows(n)
        x = 100 * g["mean_identity_share"]
        ax.plot(
            x,
            100 * g["mean_chance_share"],
            color=INK[n],
            lw=0.8,
            ls=(0, (2, 1.5)),
            zorder=2,
        )
        if n == SPREAD:
            ax.vlines(
                x,
                100 * g["observed_share_p25"],
                100 * g["observed_share_p75"],
                color=INK[n],
                lw=0.8,
                zorder=3,
            )
        ax.plot(x, 100 * g["mean_observed_share"], color=INK[n], lw=LW, zorder=4)
        _points(ax, x, 100 * g["mean_observed_share"], g["n_pairs"], INK[n], 5)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Aligned positions, same class (%)")
    ax.set_xlabel("Sequence identity of the pair (%)")
    _stars(ax, pair, "observed_agreement", 100.0)

    # protein20 note: for protein20, same class means same amino acid
    p = rows("protein20")
    px = 100 * p["mean_identity_share"].to_numpy()
    py = 100 * p["mean_observed_share"].to_numpy()
    tip_x = 80.0
    tip_y = float(np.interp(tip_x, px, py))
    ax.annotate(
        "protein20 =\nsequence identity",
        xy=(tip_x, tip_y - 1.5),
        xytext=(97, 62),
        ha="right",
        va="center",
        fontsize=6,
        color=INK["protein20"],
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.5,
            "color": INK["protein20"],
            "shrinkA": 1,
            "shrinkB": 0,
        },
    )
    checks["protein20_minus_identity_max"] = float(
        np.abs(p["mean_observed_share"] - p["mean_identity_share"]).max()
    )

    # CED-9 vs BCL2 numbers, read from the pair table
    hp_row = pair.filter(pl.col("alphabet") == SPREAD).row(0, named=True)
    ident = 100 * float(hp_row["seqid_ali"])
    same = 100 * float(hp_row["observed_agreement"])
    ncols = int(hp_row["n_cols"])
    checks["ced9"] = {
        "identity_pct": ident,
        "hp_same_class_pct": same,
        "n_cols": ncols,
        "lali": int(hp_row["lali"]),
    }
    ax.annotate(
        f"CED-9 vs BCL2: identity {ident:.1f}%\n"
        f"hp_lehninger2 same class {same:.1f}%\n"
        f"{ncols} aligned positions",
        xy=(xs, same + 3),
        xytext=(3, 95),
        ha="left",
        va="top",
        fontsize=6,
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.6,
            "color": "black",
            "mutation_scale": 5,
            "shrinkA": 0.5,
            "shrinkB": 0.5,
        },
    )

    # pair counts, once, under panel b
    nb = rows("protein20")
    x = (100 * nb["mean_identity_share"]).to_list()
    n = nb["n_pairs"].to_list()
    nax.bar(x, n, width=6.0, color=BAR_GREY, lw=0)
    for xi, ni in zip(x, n):
        nax.text(
            xi, ni + 600, f"{ni:,}", ha="center", va="bottom", fontsize=5, clip_on=False
        )
    nax.set_xlim(0, 100)
    ymax = 1.25 * max(n)
    nax.set_ylim(0, ymax)
    ticks = list(range(0, int(ymax) + 1, 20000))
    nax.set_yticks(ticks, labels=[f"{v // 1000}k" if v else "0" for v in ticks])
    nax.set_ylabel("Pairs (n)")
    nax.set_xlabel("Sequence identity of the pair (%)")
    axs["b"].set_xticks(nax.get_xticks(), labels=[])
    axs["c"].set_xticks(nax.get_xticks())
    checks["bar_counts"] = n

    for k, a in axs.items():
        a.text(
            -12.0 / pos[k][1],
            1.02,
            k,
            transform=a.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
            ha="left",
        )

    # legends above the panels
    def line(c, lw=LW, marker="o", **kw):
        return Line2D([], [], color=c, lw=lw, marker=marker, ms=MS, **kw)

    la = [
        (line(INK["protein20"]), "protein20 (amino acids)"),
        (line(INK["hp_lehninger2"]), "hp_lehninger2 (hydrophobic or polar)"),
        (line(HP_TINT, lw=0.7, marker=""), "the other 7 HP alphabets, 2 with C apart"),
        (line(INK["dayhoff6"]), "dayhoff6 (Dayhoff's 6 substitution groups)"),
        (line(INK["cys2"]), "cys2 (cysteine or not)"),
        (line(OTHER_GREY, lw=0.6, marker=""), "the other 13 alphabets"),
        (
            Line2D([], [], ls="", marker="*", ms=7, mfc="none", mec="black", mew=0.6),
            "CED-9 vs BCL2, whole Pfam Bcl-2 domain\n(one pair); star colour = alphabet",
        ),
        (
            Line2D(
                [], [], ls="", marker="o", ms=MS, mfc="white", mec="#555555", mew=0.8
            ),
            "open point: fewer than 1,000 pairs in the bin",
        ),
        (
            Line2D([], [], ls="", marker="|", ms=7, mew=0.8, color=INK[SPREAD]),
            "bar: middle half of pairs (hp_lehninger2)",
        ),
    ]
    if band is not None:
        la.append(
            (
                (
                    Patch(facecolor=CONTROL_FILL, lw=0),
                    Line2D([], [], color=CONTROL_INK, lw=0.8, ls=CONTROL_DASH),
                ),
                CONTROL_LABEL,
            )
        )
    fig.legend(
        [h for h, _ in la],
        [lab for _, lab in la],
        loc="upper left",
        bbox_to_anchor=(1.0 / w_mm, 1 - 0.8 / h_mm),
        frameon=False,
        ncol=2,
        fontsize=6,
        handlelength=1.8,
        columnspacing=1.2,
        borderaxespad=0,
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
    )
    lb = [
        (line("#555555"), "observed in the alignment"),
        (
            Line2D([], [], color="#555555", lw=0.8, ls=(0, (2, 1.5))),
            "expected by chance, from each pair's class make-up",
        ),
    ]
    fig.legend(
        [h for h, _ in lb],
        [lab for _, lab in lb],
        loc="upper left",
        bbox_to_anchor=(pos["c"][0] / w_mm, 1 - 0.8 / h_mm),
        frameon=False,
        ncol=1,
        fontsize=6,
        handlelength=2.4,
        borderaxespad=0,
    )
    fig.text(
        1.0 / w_mm,
        1 - (15.0 + extra_mm) / h_mm,
        "κ: 0 = agreement expected by chance, 1 = every aligned position in the same "
        "class.\nPfam-A 38.2 seed-alignment pairs, at least 50 aligned positions; "
        "bins of 10 points of identity, drawn at their mean identity",
        fontsize=5.5,
        color=s1.GROUP_INK,
        va="top",
    )
    s1.assert_no_text_collisions(fig)
    s1.save(fig, stem)
    print(f"wrote {stem}.pdf/.svg/.png ({w_mm} x {h_mm:.0f} mm)")
    return checks


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--by-identity", type=Path, default=BY_ID)
    p.add_argument("--ced9-bcl2", type=Path, default=PAIR)
    p.add_argument("--per-pair", type=Path, default=PER_PAIR)
    p.add_argument("--stem", type=Path, default=STEM)
    p.add_argument(
        "--control",
        type=Path,
        default=None,
        help="tables/random_two_class_summary.tsv: draw the random-alphabet band",
    )
    a = p.parse_args()
    s1.check_matplotlib()  # before the tables are written
    s1.check_fonts()

    by_id, pair, spread = load(a.by_identity, a.ced9_bcl2, a.per_pair)
    t = value_table(by_id, spread)

    # checked before any file is written
    mid = t.filter(pl.col("n_pairs") == 37085)
    k = {r["alphabet"]: r for r in mid.iter_rows(named=True)}
    print(
        "CHECK F11: 37,085-pair bin:",
        f"protein20 kappa {k['protein20']['mean_kappa']:.4f},",
        f"hp_lehninger2 kappa {k['hp_lehninger2']['mean_kappa']:.4f},",
        f"cys2 kappa defined in {k['cys2']['n_kappa_defined']:,} pairs",
    )
    s1.check(abs(k["protein20"]["mean_kappa"] - 0.199) <= 0.001, "F11 protein20")
    s1.check(abs(k["hp_lehninger2"]["mean_kappa"] - 0.394) <= 0.001, "F11 hp")
    s1.check(k["cys2"]["n_kappa_defined"] == 30373, "F11 cys2")

    tsv = a.stem.parent / f"{a.stem.name}.tsv"
    t.write_csv(tsv, separator="\t")
    star = pair.filter(pl.col("alphabet").is_in(HIGHLIGHT)).select(
        "alphabet",
        "family",
        "query",
        "target",
        "lali",
        "n_cols",
        pl.col("seqid_ali").alias("identity_share"),
        pl.col("kappa"),
        pl.col("observed_agreement").alias("observed_share"),
        pl.col("chance_agreement").alias("chance_share"),
    )
    star_tsv = a.stem.parent / f"{a.stem.name}_ced9_bcl2.tsv"
    star.write_csv(star_tsv, separator="\t")
    print(f"wrote {tsv} and {star_tsv}")

    band = None
    if a.control is not None:
        summ = pl.read_csv(a.control, separator="\t").filter(
            pl.col("alphabet") == "random_200"
        )
        x = t.filter(pl.col("alphabet") == "protein20").select(
            "identity_bin", "mean_identity_share", "n_pairs"
        )
        band = x.join(summ, on="identity_bin", how="inner", suffix="_control")
        band = band.sort("mean_identity_share")
        s1.check(band.height == 10, f"control band needs 10 bins, got {band.height}")
        s1.check(
            (band["n_pairs"] == band["n_pairs_control"]).all(),
            "control pair counts differ from the figure's bins",
        )
        band = band.select(
            "identity_bin",
            "mean_identity_share",
            "n_pairs",
            "kappa_median",
            "kappa_p2_5",
            "kappa_p97_5",
            "observed_pct_median",
            "observed_pct_p2_5",
            "observed_pct_p97_5",
        )
        band_tsv = a.stem.parent / f"{a.stem.name}_random_two_class_band.tsv"
        band.write_csv(band_tsv, separator="\t")
        print(f"wrote {band_tsv}")
    checks = draw(t, pair, a.stem, band)

    print(
        "CHECK F3: largest |protein20 observed - mean identity| over bins:",
        f"{checks['protein20_minus_identity_max']:.6f} (share)",
    )
    sp = t.filter(pl.col("alphabet") == SPREAD)
    outside = []
    for r in sp.iter_rows(named=True):
        for m, lo, hi in (
            ("mean_kappa", "kappa_p25", "kappa_p75"),
            ("mean_observed_share", "observed_share_p25", "observed_share_p75"),
        ):
            if not r[lo] <= r[m] <= r[hi]:
                outside.append((r["identity_bin"], m))
    print(
        "CHECK F4: bins where the hp_lehninger2 mean lies outside its bar:",
        outside or "none",
    )
    for n, b in checks["open_bins"].items():
        s1.check(b == {479, 688, 421}, f"F5: {n} open bins {b}")
    print(
        "CHECK F5: open points in bins of",
        sorted(checks["open_bins"]["protein20"]),
        "pairs, for all four highlighted alphabets",
    )
    print("CHECK F6: CED-9 vs BCL2 printed:", checks["ced9"])
    print("CHECK F7: bar counts:", checks["bar_counts"])


if __name__ == "__main__":
    main()
