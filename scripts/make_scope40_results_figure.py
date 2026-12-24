#!/usr/bin/env python3
"""SCOPe40 Results figure and the two small tables it is drawn from.

Two steps, so the figure can be rebuilt from the repo alone:

  python scripts/make_scope40_results_figure.py --collect   # needs ~/data/scope (see SOURCES)
  python scripts/make_scope40_results_figure.py             # tables/ -> figures/

--collect reads the result tables of the kmerseek SCOPe40 runs (pipeline
nextflow-runs/scope40-alphabet-ksize-v040) and the TEA paper's per-query files for Foldseek, TEA and MMseqs2 (data/tea_scope40_rocx_files), checks
each file's sha256, and writes

  tables/scope40_results_section_auc.tsv             one row per tool or search and SCOP level
  tables/scope40_results_section_identity_bands.tsv  pairs above the first false positive, by identity

Every kmerseek AUC is `auc_ref_db`: per query, true positives ranked above the first
different-fold hit, divided by every true positive in the database, averaged over the 5,713
queries of the Foldseek and MMseqs2 files (a query with no hit counts as 0). Extension searches
are ranked by region_evalue, exact searches by jaccard, as in notebook 277.

Versions. The single searches are kmerseek 0.5.0 (PR 229, 22 alphabets) with protein20 from
0.5.1: 0.5.0 did not extend protein20 regions (kmerseek PR 171), and 0.5.1 changes no other
alphabet. The eight searches combined, their identity bands and the shuffled-query control
are still kmerseek 0.4.0 (PR 107) until `make run-v051-combine-lowk-sbatch` and its shuffled
twin have run; every row's `tool` column names its version.

k sizes. `k_choice` says how a single search's k was picked: "best on SCOPe40" is the
alphabet's highest same-family value over every k searched. The other two values are the k
sizes of the Botryllus proteome search against Swiss-Prot (2026-10-28, 19 alphabets, listed in
tables/botryllus_proteome_search_ksizes.tsv): for each alphabet, the k whose k-mers carry about
as many bits as protein20 k-mers of length 6 (about 25 bits) and of length 7 (about 29 bits).
At those k the row is the mismatch penalty with the highest same-family value.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
DATA = Path.home() / "data/scope"
AUC_TSV = REPO / "tables/scope40_results_section_auc.tsv"
BANDS_TSV = REPO / "tables/scope40_results_section_identity_bands.tsv"
BOTRYLLUS_K_TSV = REPO / "tables/botryllus_proteome_search_ksizes.tsv"
BEST_K = "best on SCOPe40"
BOTRYLLUS_K = {
    6: "Botryllus proteome search, bits of protein20 k = 6",
    7: "Botryllus proteome search, bits of protein20 k = 7",
}
FIG_STEM = REPO / "figures/scope40_results_section_kmerseek_vs_foldseek_tea_mmseqs2"

RUN = "results-scope40-alphabet-ksize-v040"
SOURCES = {
    # Sherlock /scratch/users/olgabot/scope/<folder>/<file>, head jobs 55038462 and 55162377
    "all_searches": (
        DATA / "results-scope40-alphabet-ksize-v050/scope40_v050_auc.tsv",
        "3c116ea7592c2737e56a80ffef787b07ccf35884965555b3eb8da8304b164f68",
    ),
    "protein20_v051": (
        DATA / "results-scope40-alphabet-ksize-v051-protein20/scope40_v051_auc.tsv",
        "f613392f57f664285f27a046171441c6e6ee3a9e88ccd0f4166c439c548fc87e",
    ),
    "combined_auc": (DATA / f"{RUN}-combine-lowk/scope40_v040_combined_auc.tsv", None),
    "combined_bands": (
        DATA / f"{RUN}-combine-lowk/scope40_v040_combined_bands.tsv",
        None,
    ),
    "shuffled_auc": (
        DATA / f"{RUN}-combine-lowk-shuffled-k2-seed1/scope40_v040_combined_auc.tsv",
        None,
    ),
    "shuffled_bands": (
        DATA / f"{RUN}-combine-lowk-shuffled-k2-seed1/scope40_v040_combined_bands.tsv",
        None,
    ),
}
LEVELS = ["family", "superfamily", "fold"]
ROCX_COLUMN = {"family": "FAM", "superfamily": "SFAM", "fold": "FOLD"}

# Alphabet size groups, largest first (clear-figures rule 7d).
GROUPS = [
    ("20 letters", ["protein20"]),
    (
        "12 to 18 letters",
        ["massspec18", "uniprot18", "hsdm17", "wass14", "sdm12", "mmseqs12"],
    ),
    (
        "4 to 8 letters",
        [
            "funcgroups8",
            "gbmr7",
            "dayhoff6",
            "wwmj5",
            "aro_hyd_arg_chg_pol5",
            "polarity4",
            "gbmr4",
            "aro_hyd_chg_pol4",
        ],
    ),
    (
        "2 or 3 letters\n(hydrophobic/polar)",
        [
            "hp_lehninger_hpc3",
            "hp_pbotc_1st_ed_hpc3",
            "hp_thomas_dill2",
            "hp_thomas_dill_no_c2",
            "hp_lehninger_c_nonpolar2",
            "hp_pbotc_1st_ed2",
            "hp_lehninger2",
            "hp_kyte_doolittle2",
        ],
    ),
]
SETTING_WORDS = {
    "exact": "exact",
    "c_max": "C = c_max",
    "c2": "C = 2",
    "c_opt": "C = c_opt",
    "c_min": "C = c_min",
    "c_min_x1.1": "C = 1.1 c_min",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_source(key):
    path, want = SOURCES[key]
    got = sha256(path)
    if want and got != want:
        sys.exit(f"{path}: sha256 {got}, expected {want}")
    print(f"{key}: {path} sha256 {got}")
    return (
        pl.read_csv(path, separator="\t", infer_schema_length=200_000),
        f"{path.parent.name}/{path.name} sha256 {got[:12]}",
    )


def collect():
    rows = []
    queries = None
    for tool, stem, kind in [
        ("Foldseek", "foldseek", "structure"),
        ("TEA", "tea_all", "sequence, language model"),
        ("MMseqs2", "mmseqs", "sequence"),
    ]:
        path = REPO / f"data/tea_scope40_rocx_files/{stem}.rocx"
        # foldseek.rocx and mmseqs.rocx are tab-separated, tea_all.rocx comma-separated.
        with path.open() as handle:
            separator = "\t" if "\t" in handle.readline() else ","
        rocx = pl.read_csv(path, separator=separator)
        # tea_all.rocx has 24 queries more than the other two files; every tool is averaged
        # over the 5,713 queries of foldseek.rocx.
        if queries is None:
            queries = rocx["NAME"]
        rocx = rocx.filter(pl.col("NAME").is_in(queries.implode()))
        assert rocx.height == 5713 and rocx["NAME"].n_unique() == 5713, (
            stem,
            rocx.height,
        )
        for level in LEVELS:
            rows.append(
                dict(
                    group="other tools",
                    tool=tool,
                    label=f"{tool} ({kind})",
                    alphabet=None,
                    ksize=None,
                    setting=None,
                    k_choice=None,
                    n_searches=None,
                    queries="real",
                    level=level,
                    n_queries=rocx.height,
                    n_queries_with_hits=None,
                    auc=rocx[ROCX_COLUMN[level]].mean(),
                    source=f"data/tea_scope40_rocx_files/{stem}.rocx sha256 {sha256(path)[:12]}",
                )
            )

    for key, query_set in [
        ("combined_auc", "real"),
        ("shuffled_auc", "shuffled, dipeptide counts kept"),
    ]:
        combined, src = read_source(key)
        best = combined.filter(pl.col("method") == "best_of_n")
        for level in LEVELS:
            r = best.filter(pl.col("level") == level).row(0, named=True)
            rows.append(
                dict(
                    group="kmerseek, 8 searches",
                    tool="kmerseek 0.4.0",
                    label="kmerseek 0.4.0, smallest\nE-value of 8 searches",
                    alphabet=None,
                    ksize=None,
                    setting=r["searches"],
                    k_choice=None,
                    n_searches=r["n_searches"],
                    queries=query_set,
                    level=level,
                    n_queries=r["n_queries_ref"],
                    n_queries_with_hits=r["n_ref_with_hits"],
                    auc=r["auc_ref_db"],
                    source=src,
                )
            )

    v050, src_v050 = read_source("all_searches")
    v051, src_v051 = read_source("protein20_v051")
    assert v051["alphabet"].unique().to_list() == ["protein20"]
    # protein20 comes from 0.5.1 only; the 0.5.0 protein20 rows are dropped, not mixed in.
    searches = pl.concat(
        [
            v050.filter(pl.col("alphabet") != "protein20").with_columns(
                tool=pl.lit("kmerseek 0.5.0"), source=pl.lit(src_v050)
            ),
            v051.with_columns(tool=pl.lit("kmerseek 0.5.1"), source=pl.lit(src_v051)),
        ],
        how="vertical_relaxed",
    )
    n = searches.select("alphabet", "ksize", "setting").unique().height
    assert n == 1696, n
    assert searches["alphabet"].n_unique() == sum(len(a) for _, a in GROUPS) == 23
    ranked = searches.filter(
        (pl.col("status") == "ok")
        & (
            ((pl.col("setting") != "exact") & (pl.col("score") == "region_evalue"))
            | ((pl.col("setting") == "exact") & (pl.col("score") == "jaccard"))
        )
    )
    family = ranked.filter(pl.col("level") == "family").sort(
        ["auc_ref_db", "ksize"], descending=[True, False]
    )
    for group, alphabets in GROUPS:
        for alphabet in alphabets:
            top = family.filter(pl.col("alphabet") == alphabet).row(0, named=True)
            same = ranked.filter(
                (pl.col("alphabet") == alphabet)
                & (pl.col("ksize") == top["ksize"])
                & (pl.col("setting") == top["setting"])
            )
            for level in LEVELS:
                r = same.filter(pl.col("level") == level).row(0, named=True)
                rows.append(
                    dict(
                        group=group,
                        tool=top["tool"],
                        label=f"{alphabet}, k = {top['ksize']}, {SETTING_WORDS[top['setting']]}",
                        alphabet=alphabet,
                        ksize=top["ksize"],
                        setting=top["setting"],
                        k_choice=BEST_K,
                        n_searches=1,
                        queries="real",
                        level=level,
                        n_queries=r["n_queries_ref"],
                        n_queries_with_hits=r["n_ref_with_hits"],
                        auc=r["auc_ref_db"],
                        source=top["source"],
                    )
                )
    botryllus = pl.read_csv(BOTRYLLUS_K_TSV, separator="\t")
    assert botryllus.height == 38 and botryllus["alphabet"].n_unique() == 19
    group_of = {a: g for g, alphabets in GROUPS for a in alphabets}
    for b in botryllus.sort("protein20_k", "alphabet").iter_rows(named=True):
        at_k = family.filter(
            (pl.col("alphabet") == b["alphabet"]) & (pl.col("ksize") == b["ksize"])
        )
        assert at_k.height > 0, b
        top = at_k.row(0, named=True)
        same = ranked.filter(
            (pl.col("alphabet") == b["alphabet"])
            & (pl.col("ksize") == b["ksize"])
            & (pl.col("setting") == top["setting"])
        )
        for level in LEVELS:
            r = same.filter(pl.col("level") == level).row(0, named=True)
            rows.append(
                dict(
                    group=group_of[b["alphabet"]],
                    tool=top["tool"],
                    label=f"{b['alphabet']}, k = {b['ksize']}, {SETTING_WORDS[top['setting']]}",
                    alphabet=b["alphabet"],
                    ksize=b["ksize"],
                    setting=top["setting"],
                    k_choice=BOTRYLLUS_K[b["protein20_k"]],
                    n_searches=1,
                    queries="real",
                    level=level,
                    n_queries=r["n_queries_ref"],
                    n_queries_with_hits=r["n_ref_with_hits"],
                    auc=r["auc_ref_db"],
                    source=top["source"],
                )
            )
    auc = pl.DataFrame(rows, infer_schema_length=None)
    assert auc.height == 84 + 38 * 3, auc.height
    AUC_TSV.parent.mkdir(exist_ok=True)
    auc.write_csv(AUC_TSV, separator="\t", float_precision=6)
    print(f"wrote {AUC_TSV} ({auc.height} rows)")

    bands = []
    for key, query_set in [
        ("combined_bands", "real"),
        ("shuffled_bands", "shuffled, dipeptide counts kept"),
    ]:
        b, src = read_source(key)
        b = b.filter(pl.col("method").is_in(["best_of_n", "single:hsdm17.k4.c_max"]))
        bands.append(
            b.select(
                pl.lit(query_set).alias("queries"),
                "method",
                "category",
                "identity_band",
                "n_pairs",
                "n_above_first_fp",
                pl.lit(src).alias("source"),
            )
        )
    bands = pl.concat(bands).with_columns(
        share_above_first_fp=pl.col("n_above_first_fp") / pl.col("n_pairs")
    )
    bands.write_csv(BANDS_TSV, separator="\t", float_precision=6)
    print(f"wrote {BANDS_TSV} ({bands.height} rows)")


def draw():
    sys.path.insert(0, str(REPO / "notebooks"))
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pubfig as pf

    pf.use_style()
    blue, red, green, purple = (
        pf.OKABE_ITO["blue"],
        pf.OKABE_ITO["vermillion"],
        pf.OKABE_ITO["bluish_green"],
        pf.OKABE_ITO["reddish_purple"],
    )
    everything = pl.read_csv(AUC_TSV, separator="\t").filter(
        pl.col("queries") == "real"
    )
    at_botryllus_k = everything.filter(pl.col("k_choice") == BOTRYLLUS_K[6])
    auc = everything.filter(
        pl.col("k_choice").is_null() | (pl.col("k_choice") == BEST_K)
    )
    bands = pl.read_csv(BANDS_TSV, separator="\t")

    # Row positions, top to bottom, with a gap between groups.
    order, y, ypos, group_mid = [], 0.0, {}, []
    group_rows = [
        (
            "",
            [
                "Foldseek (structure)",
                "TEA (sequence, language model)",
                "MMseqs2 (sequence)",
            ],
        ),
        ("", ["kmerseek 0.4.0, smallest\nE-value of 8 searches"]),
    ]
    fam = auc.filter(pl.col("level") == "family")
    for group, alphabets in GROUPS:
        labels = (
            fam.filter(pl.col("alphabet").is_in(alphabets))
            .sort("auc", descending=True)["label"]
            .to_list()
        )
        group_rows.append((group, labels))
    for group, labels in group_rows:
        start = y
        for label in labels:
            ypos[label] = y
            order.append(label)
            y += 1
        group_mid.append((group, (start + y - 1) / 2))
        y += 0.8
    n_marks = 0

    fig = plt.figure(
        figsize=(pf.TWO_COLUMN_MM * pf.MM, 128 * pf.MM), layout="constrained"
    )
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95])
    ax_f = fig.add_subplot(grid[0])
    ax_s = fig.add_subplot(grid[1], sharey=ax_f)
    ax_i = fig.add_subplot(grid[2])

    def style(row):
        if row["tool"] == "Foldseek":
            return dict(marker="s", color=red)
        if row["tool"] == "TEA":
            return dict(marker="s", color=purple)
        if row["tool"] == "MMseqs2":
            return dict(marker="s", color=green)
        if row["group"] == "kmerseek, 8 searches":
            return dict(marker="D", color=blue)
        return dict(marker="o", color=blue)

    for ax, level, xlabel in [
        (ax_f, "family", "Same family"),
        (ax_s, "superfamily", "Same superfamily, different family"),
    ]:
        d = auc.filter(pl.col("level") == level)
        for row in d.iter_rows(named=True):
            yy = ypos[row["label"]]
            ax.axhline(yy, color="#e3e3e3", linewidth=0.3, zorder=0)
            ax.plot(
                row["auc"], yy, linestyle="none", markersize=3.5, zorder=3, **style(row)
            )
            ax.annotate(
                f"{row['auc']:.3f}",
                (row["auc"], yy),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=5,
            )
            n_marks += 1
        row_of = {
            r["alphabet"]: ypos[r["label"]]
            for r in d.iter_rows(named=True)
            if r["alphabet"]
        }
        for row in at_botryllus_k.filter(pl.col("level") == level).iter_rows(
            named=True
        ):
            ax.plot(
                row["auc"],
                row_of[row["alphabet"]],
                linestyle="none",
                marker="o",
                color=blue,
                markerfacecolor="white",
                markeredgewidth=0.6,
                markersize=3,
                zorder=2,
            )
            n_marks += 1
        ax.set_xlabel(
            f"{xlabel}:\nshare ranked above the first\ndifferent-fold hit (mean of 5,713 queries)"
        )
        ax.set_xlim(0, 0.95 if level == "family" else 0.72)
        ax.margins(y=0.02)
    ax_f.set_yticks([ypos[label] for label in order], order)
    ax_f.invert_yaxis()
    ax_s.tick_params(labelleft=False)
    for group, mid in group_mid:
        if group:
            ax_s.text(
                0.99,
                mid,
                group,
                transform=ax_s.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=5,
                color="#444444",
            )

    # Panel c: same searches combined, pairs split by identity over the structure-aligned columns.
    band_order = ["0-20%", "20-30%", "30-40%", "40-60%", "60-100%"]
    band_ticks = ["<20", "20-30", "30-40", "40-60", ">60"]
    series = [
        (
            "real",
            "same_family",
            dict(marker="D", color=blue, markerfacecolor=blue),
            "same family",
        ),
        (
            "real",
            "same_superfamily_diff_family",
            dict(marker="D", color=blue, markerfacecolor="white"),
            "same superfamily, different family",
        ),
        (
            "shuffled, dipeptide counts kept",
            "same_family",
            dict(marker="v", color=pf.GREY, markerfacecolor=pf.GREY),
            "same family, shuffled queries",
        ),
    ]
    for queries, category, kw, _ in series:
        d = bands.filter(
            (pl.col("queries") == queries)
            & (pl.col("method") == "best_of_n")
            & (pl.col("category") == category)
        )
        d = d.join(
            pl.DataFrame({"identity_band": band_order, "x": range(5)}),
            on="identity_band",
        ).sort("x")
        assert d.height == 5, (queries, category, d.height)
        ax_i.plot(
            d["x"],
            100 * d["share_above_first_fp"],
            linewidth=0.8,
            markersize=3.5,
            zorder=3,
            **kw,
        )
        n_marks += d.height
    ax_i.set_xticks(range(5), band_ticks)
    ax_i.set_xlabel("Identical residues over the\nstructure-aligned columns (%)")
    ax_i.set_ylabel(
        "Pairs ranked above the query's first\ndifferent-fold hit (% of pairs in the band)"
    )
    ax_i.set_ylim(-3, 104)
    ax_i.yaxis.grid(True, color="#e3e3e3", linewidth=0.3)

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            color=red,
            markersize=3.5,
            label="Foldseek (structures)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            color=purple,
            markersize=3.5,
            label="TEA (sequences, letters from a protein language model)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            color=green,
            markersize=3.5,
            label="MMseqs2 (sequences)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=blue,
            markersize=3.5,
            label="kmerseek 0.5.0, one search (the alphabet's best k); protein20 is 0.5.1",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            color=blue,
            markersize=3.5,
            label="kmerseek 0.4.0, 8 searches combined (in c: same-family pairs)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            color=blue,
            markerfacecolor="white",
            markeredgewidth=0.6,
            markersize=3,
            label="the same alphabet at its Botryllus proteome search k (about 25 bits per k-mer)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            color=blue,
            markerfacecolor="white",
            markersize=3.5,
            label="8 searches combined, same superfamily, different family (c)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="v",
            color=pf.GREY,
            markersize=3.5,
            label="8 searches combined, shuffled queries, same family (c)",
        ),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    for ax, letter in zip([ax_f, ax_s, ax_i], "abc"):
        pf.panel_label(ax, letter)
    FIG_STEM.parent.mkdir(exist_ok=True)
    pf.save(fig, str(FIG_STEM), formats=("pdf", "svg", "png"))
    print(
        f"drew {n_marks} marks: {auc.filter(pl.col('level') != 'fold').height} AUC values, {at_botryllus_k.filter(pl.col('level') != 'fold').height} at the Botryllus k and 15 band values"
    )
    print(f"wrote {FIG_STEM}.pdf .svg .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--collect",
        action="store_true",
        help="rebuild the two tables from ~/data/scope",
    )
    args = parser.parse_args()
    if args.collect:
        collect()
    draw()
