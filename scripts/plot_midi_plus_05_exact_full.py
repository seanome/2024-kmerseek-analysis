"""Fmax of a full kmerseek 0.5.0 run: 79 settings, nine target species.

Reads the combined score table copied from Sherlock (path on the command line, .csv or
.parquet) and the search mode, "exact" (the default) or "extend". Writes
tables/midi_plus_05_<mode>_full_fmax.csv (one row per setting and species),
tables/midi_plus_05_<mode>_full_median_fmax.csv (one row per setting) and
figures/midi_plus_05_<mode>_full_fmax.{svg,png}.

In "extend" mode the exact run's table, written by an earlier call, is read back: each
setting's exact median goes into the median table and is drawn in grey behind the
extended one. Run "exact" first.

    python scripts/plot_midi_plus_05_exact_full.py <all_domain_metrics.csv>
    python scripts/plot_midi_plus_05_exact_full.py <all_domain_metrics.parquet> extend
"""

import sys
from pathlib import Path

import polars as pl

# The tables and the figure go into the repository, whichever folder the script is run from.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

CUTOFF = 0.10
EXACT_GREY = "#9a9a9a"
EXACT_LABEL = "exact search, same setting"
GROUPS = {
    "2 letters (hydrophobic or polar)": (pf.OKABE_ITO["blue"], "o"),
    "6 letters (dayhoff6)": (pf.OKABE_ITO["vermillion"], "^"),
    "20 letters (protein20)": (pf.OKABE_ITO["bluish_green"], "s"),
}


def group_of(alphabet):
    if alphabet.startswith("hp_"):
        return "2 letters (hydrophobic or polar)"
    return (
        "6 letters (dayhoff6)" if alphabet == "dayhoff6" else "20 letters (protein20)"
    )


def main(metrics_path, mode="exact"):
    assert mode in ("exact", "extend"), mode
    stem = f"midi_plus_05_{mode}_full"
    read = pl.scan_parquet if str(metrics_path).endswith(".parquet") else pl.scan_csv
    kwargs = {} if read is pl.scan_parquet else {"infer_schema_length": 20000}
    keep = (
        (pl.col("stratum_axis") == "all")
        & (pl.col("split") == "all")
        & ~pl.col("dedup_transfers")
    )
    cols = [
        "variant",
        "species",
        "species_mya",
        "n_calls",
        "precision",
        "recall",
        "fmax",
    ]
    table = (
        read(metrics_path, **kwargs)
        .filter(keep)
        .select(cols)
        .collect()
        .with_columns(
            pl.col("variant").str.extract(r"^(.*)_k\d+_lc", 1).alias("alphabet"),
            pl.col("variant").str.extract(r"_k(\d+)_lc", 1).cast(pl.Int64).alias("k"),
        )
        .sort("alphabet", "k", "species_mya")
    )
    assert table.group_by("variant").len()["len"].unique().to_list() == [9]
    (REPO / "tables").mkdir(exist_ok=True)
    table.write_csv(REPO / "tables" / f"{stem}_fmax.csv")
    # Tied medians are ordered by alphabet and k, so a rerun writes the same row order.
    median = (
        table.group_by("alphabet", "k", "variant")
        .agg(
            pl.col("fmax").median().alias("median_fmax_nine_species"),
            pl.col("fmax").min().alias("min_fmax"),
            pl.col("fmax").max().alias("max_fmax"),
        )
        .sort(
            ["median_fmax_nine_species", "alphabet", "k"],
            descending=[True, False, False],
        )
    )
    exact = None
    if mode == "extend":
        # The exact run's score for every setting and species, to draw behind the extended one.
        exact = pl.read_csv(
            REPO / "tables" / "midi_plus_05_exact_full_fmax.csv"
        ).select("variant", "species", pl.col("fmax").alias("fmax_exact"))
        assert exact.height == table.height
        exact_median = exact.group_by("variant").agg(
            pl.col("fmax_exact").median().alias("median_fmax_exact")
        )
        median = median.join(
            exact_median, on="variant", how="left", maintain_order="left"
        )
        assert median["median_fmax_exact"].null_count() == 0
    median.write_csv(REPO / "tables" / f"{stem}_median_fmax.csv")
    best = median.row(0, named=True)
    top = max(median["median_fmax_nine_species"].max(), CUTOFF)

    pf.use_style()
    fig, (ax, bx) = pf.figure(pf.TWO_COLUMN_MM, 55, ncols=2)
    if exact is not None:
        ax.plot(
            median["k"],
            median["median_fmax_exact"],
            ".",
            color=EXACT_GREY,
            ms=3,
            label=EXACT_LABEL,
        )
    for name, (colour, marker) in GROUPS.items():
        rows = median.filter(
            pl.col("alphabet").map_elements(group_of, return_dtype=pl.String) == name
        )
        ax.plot(
            rows["k"],
            rows["median_fmax_nine_species"],
            marker,
            color=colour,
            ms=3,
            label=name,
        )
    ax.axhline(CUTOFF, color="black", lw=0.6, ls="--")
    # In the extended run the points at k = 40 sit on the line, so the label goes to the left.
    label_x, label_ha = (40, "right") if mode == "exact" else (4.5, "left")
    ax.text(
        label_x, CUTOFF, "decision cut-off 0.10 ", ha=label_ha, va="bottom", fontsize=6
    )
    ax.plot(
        best["k"], best["median_fmax_nine_species"], "o", mfc="none", mec="black", ms=6
    )
    ax.annotate(
        f"best: {best['alphabet']}, k = {best['k']}\nmedian {best['median_fmax_nine_species']:.3f}",
        (best["k"], best["median_fmax_nine_species"]),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=6,
    )
    ax.set_xlabel("k-mer length k (residues)")
    ax.set_ylabel("Median Fmax over nine species")
    ax.set_ylim(0, 0.12 if mode == "exact" else top * 1.45)
    if mode == "exact":
        ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8))
    else:
        ax.legend(loc="upper right", ncols=2)

    rows = table.filter(pl.col("variant") == best["variant"])
    if exact is not None:
        rows = rows.join(exact, on=["variant", "species"], how="left")
        bx.plot(rows["species_mya"], rows["fmax_exact"], ".", color=EXACT_GREY, ms=3)
    bx.plot(
        rows["species_mya"], rows["fmax"], "^", color=pf.OKABE_ITO["vermillion"], ms=3
    )
    for sp, x, y in zip(rows["species"], rows["species_mya"], rows["fmax"]):
        placed = {"ciona": ((-3, -7), "right"), "fly": ((0, 5), "center")}
        if mode == "extend":
            placed["chicken"] = ((-3, -8), "right")
        offset, ha = placed.get(sp, ((3, 3), "left"))
        bx.annotate(
            sp, (x, y), xytext=offset, textcoords="offset points", fontsize=5, ha=ha
        )
    bx.axhline(CUTOFF, color="black", lw=0.6, ls="--")
    bx.set_xlabel("Time since the species split from human (million years)")
    bx.set_ylabel(f"Fmax, {best['alphabet']}, k = {best['k']}")
    bx.set_ylim(-0.02, 0.6 if mode == "exact" else 1.0)
    bx.set_xlim(0, 2200)
    for a, letter in zip((ax, bx), "ab"):
        pf.panel_label(a, letter)
    (REPO / "figures").mkdir(exist_ok=True)
    pf.save(fig, REPO / "figures" / f"{stem}_fmax")


if __name__ == "__main__":
    main(*sys.argv[1:3])
