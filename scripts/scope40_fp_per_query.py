"""SCOPe40: relatives found at a fixed number of false positives per query, and whether
kmerseek's reported E-value equals that measured number.

A different-fold hit is a known wrong answer. Sort all hits of the 5,713 benchmark queries by
score and count different-fold hits per query down to a cut-off: that count is an E-value
measured on the benchmark. It needs no statistical model, so it puts every tool and every
kmerseek score column on one axis.

Inputs (--collect)
  --fp      folder of <name>.fp_per_query.tsv and <name>.evalue_check.tsv written by
            nextflow-runs/scope40-hitlists/bin/scope40_curves.py (make fp-per-query-sbatch).
            Names: the seven tools of scope40_roc_curves.py; kmerseek.<alphabet>.k<k>.<setting>
            (kmerseek 0.5.0 or 0.6.0, see --version; ranked by its region E-value, or by the
            Jaccard index for the one exact search); the same with .by_<column> when ranked by
            another score column (0.5.0 only).
  --merged  folder written by scope40_merge_measured.py (make merge-measured-sbatch).

Outputs
  tables/scope40_fp_per_query_curves.tsv      every curve: name, n_fp, fp_per_query,
                                              worst_score_in_list, sensitivity per level
  tables/scope40_fp_per_query_at.tsv          each curve read at 0.1, 1 and 10 false positives
                                              per query (list_ended: the hit list has fewer)
  tables/scope40_evalue_check.tsv             reported E-value cut-off against measured count
  tables/scope40_merge_measured_summary.tsv   the eight searches merged, both rules
  figures/scope40_fp_per_query_tools_and_kmerseek_v050.{svg,png}
  figures/scope40_reported_evalue_against_measured_kmerseek_v050.{svg,png}
  figures/scope40_fp_per_query_by_score_column_kmerseek_v050.{svg,png}
  figures/scope40_fp_per_query_eight_searches_merged_kmerseek_v050.{svg,png}

--version v060 (kmerseek 0.6.0; the default, v050, is everything above): --merged is not
read, and the outputs are
  tables/scope40_fp_per_query_curves_v060.tsv
  tables/scope40_fp_per_query_at_v060.tsv
  tables/scope40_evalue_check_v060.tsv
  figures/scope40_fp_per_query_tools_and_kmerseek_v060.{svg,png}
  figures/scope40_reported_evalue_against_measured_kmerseek_v060.{svg,png}  (region E-value only)
There is no merged figure and no by-score-column figure for 0.6.0: those curves were not made.

--fp-rule different-superfamily (only with --version v060): the curves in --fp count a hit in
another superfamily as false (scope40_curves.py --fp-rule). The outputs get the suffix
_v060_sf_rule in place of _v060, have no fold level (two panels, no fold column), and the
axes say "Different-superfamily hits per query".

Without --collect the figures are redrawn from the tables.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
sys.path.insert(0, str(REPO / "scripts"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402
from scope40_roc_curves import TOOLS, kmerseek_parts  # noqa: E402

TABLES, FIGURES = REPO / "tables", REPO / "figures"
CURVES = TABLES / "scope40_fp_per_query_curves.tsv"
AT = TABLES / "scope40_fp_per_query_at.tsv"
CHECK = TABLES / "scope40_evalue_check.tsv"
MERGE = TABLES / "scope40_merge_measured_summary.tsv"
# kmerseek version: the label in figure legends and the suffix of 0.6.0 tables and figures
VERSION_LABEL = {"v050": "0.5.0", "v060": "0.6.0"}
LEVELS = ["family", "superfamily", "fold"]  # --fp-rule different-superfamily drops "fold"
FP_LABEL = "Different-fold hits per query"  # the x axis; "Different-superfamily ..." with that rule
OUT_SUFFIX = None  # suffix of the 0.6.0 figures: "v060", or "v060_sf_rule" with that rule
N_QUERIES = 5713
READ_AT = (0.1, 1.0, 10.0)
MIN_FP = 10  # a measured count below 10 different-fold hits is too noisy to draw
X_TICKS = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
X_LABELS = ["0.001", "0.01", "0.1", "1", "10", "100", "1,000"]
GROUP_COLOUR = [pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")]
# score column -> label, colour, line style; columns of one kind share a colour
SCORE_COLUMNS = {
    # region_ka_evalue is not drawn: in both searches it equals the region E-value on every
    # row that has one, so its line would lie under the first one (see the E-value check figure)
    "": ("region E-value (used for ranking)", "black", "-"),
    "region_run_evalue": ("E-value, longest exact run only", "black", ":"),
    "region_ka_bits": ("bit score of the extended region", pf.GREY, "-"),
    "region_tail_probability": ("Poisson P value, region", pf.OKABE_ITO["vermillion"], "-"),
    "query_poisson_pvalue": ("Poisson P value, whole query", pf.OKABE_ITO["vermillion"], "--"),
    "region_tfidf": ("TF-IDF, summed over the region", pf.OKABE_ITO["blue"], "-"),
    "region_mean_idf": ("TF-IDF, mean per k-mer", pf.OKABE_ITO["blue"], "--"),
    "jaccard": ("Jaccard index of the k-mer sets", pf.OKABE_ITO["bluish_green"], "-"),
    "containment": ("containment of the query's k-mers", pf.OKABE_ITO["bluish_green"], "--"),
}
BY_COLUMN_SEARCHES = {"hsdm17.k4.c_max": "hsdm17 (17 letters), k = 4",
                      "hp_thomas_dill2.k16.c2": "hp_thomas_dill2 (hydrophobic/polar), k = 16"}
MERGED = {"merged_reported": ("eight searches, smallest reported E-value", pf.OKABE_ITO["vermillion"], "-"),
          "merged_measured_seed1": ("eight searches, smallest measured count", pf.OKABE_ITO["blue"], "-")}


def split_name(name):
    """(search, score column) of a curve name; the column is '' for the search's own ranking."""
    search, _, col = name.partition(".by_")
    return search, col


def collect(fp_dir, merged_dir):
    """Read every curve and E-value check in fp_dir and write the curves and check tables.
    merged_dir is None for 0.6.0: then no merged list is read and no merge summary written."""
    curves, checks = [], []
    for path in sorted(fp_dir.glob("*.fp_per_query.tsv")):
        name = path.name[: -len(".fp_per_query.tsv")]
        d = pl.read_csv(path, separator="\t", schema_overrides={"worst_score_in_list": pl.Float64},
                        null_values=["inf", "-inf", "NaN"])
        assert d["n_queries"].unique().to_list() == [N_QUERIES], (name, d["n_queries"].unique())
        assert d["n_fp"].is_sorted() and d["sensitivity_family"].is_sorted(), name
        curves.append(d.drop("n_queries").select(pl.lit(name).alias("name"), pl.all()))
    for path in sorted(fp_dir.glob("*.evalue_check.tsv")):
        name = path.name[: -len(".evalue_check.tsv")]
        d = pl.read_csv(path, separator="\t")
        assert d["n_queries"].unique().to_list() == [N_QUERIES], name
        checks.append(d.drop("n_queries").select(pl.lit(name).alias("name"), pl.all()))
    merged = [] if merged_dir is None else merged_dir.glob("merged_*.fp_per_query.tsv")
    for name in sorted(p.name[: -len(".fp_per_query.tsv")] for p in merged):
        d = pl.read_csv(merged_dir / f"{name}.fp_per_query.tsv", separator="\t",
                        schema_overrides={"worst_score_in_list": pl.Float64})
        assert d["n_queries"].unique().to_list() == [N_QUERIES], name
        curves.append(d.drop("n_queries").select(pl.lit(name).alias("name"), pl.all()))
    curves, checks = pl.concat(curves), pl.concat(checks)
    if "fold" not in LEVELS:  # the superfamily rule writes sensitivity_fold empty: leave it out
        assert curves["sensitivity_fold"].null_count() == curves.height
        curves = curves.drop("sensitivity_fold")
    else:  # the default rule fills sensitivity_fold: an empty one means --fp holds superfamily-rule curves
        assert curves["sensitivity_fold"].null_count() == 0, "--fp has curves with an empty sensitivity_fold"
    TABLES.mkdir(exist_ok=True)
    curves.write_csv(CURVES, separator="\t", float_precision=6)
    checks.write_csv(CHECK, separator="\t")
    if merged_dir is None:
        return curves, checks, None
    summary = pl.read_csv(merged_dir / "merge_summary.tsv", separator="\t")
    summary.write_csv(MERGE, separator="\t", float_precision=5)
    return curves, checks, summary


def read_at(curves):
    """Each curve at READ_AT false positives per query: the row with exactly that many
    different-fold hits, which scope40_curves.py always keeps, or the last row of a shorter list."""
    rows = []
    for (name,), d in curves.group_by("name", maintain_order=True):
        last = d["n_fp"][-1]
        for x in READ_AT:
            want = min(int(x * N_QUERIES), last)
            r = d.filter(pl.col("n_fp") == want)
            assert r.height == 1, (name, x, want)
            rows.append({"name": name, "fp_per_query": x, "list_ended": want == last and last < int(x * N_QUERIES),
                         **{f"sensitivity_{lv}": r[f"sensitivity_{lv}"][0] for lv in LEVELS}})
    out = pl.DataFrame(rows)
    out.write_csv(AT, separator="\t", float_precision=4)
    return out


def ratio_axis(ax, lo=0.001, hi=1000):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    keep = [(t, lab) for t, lab in zip(X_TICKS, X_LABELS) if lo <= t <= hi]
    ax.set_xticks([t for t, _ in keep], [lab for _, lab in keep])
    ax.minorticks_off()


def xy(d, level):
    d = d.filter(pl.col("n_fp") > 0)
    return d["fp_per_query"].to_numpy(), d[f"sensitivity_{level}"].to_numpy()


def draw_tools(curves, version="v050"):
    """Figure 1: every tool and every kmerseek search, its own ranking."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = [n for n in curves["name"].unique(maintain_order=True) if ".by_" not in n and not n.startswith("merged_")]
    kmerseek = sorted(n for n in names if kmerseek_parts(n))
    tools = [n for n in TOOLS if n in names]
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 68, ncols=len(LEVELS), sharey=False)
    for ax, lv, letter in zip(axs, LEVELS, "abc"):
        for name in kmerseek + tools:
            x, y = xy(curves.filter(pl.col("name") == name), lv)
            if name in TOOLS:
                ax.plot(x, y, color=TOOLS[name][1], linestyle=TOOLS[name][2], linewidth=1, zorder=3)
            else:
                ax.plot(x, y, color=GROUP_COLOUR[alphabet_size_group(kmerseek_parts(name)[1])], linewidth=0.5,
                        alpha=0.8, zorder=2)
        for x in READ_AT:
            ax.axvline(x, color="#dddddd", linewidth=0.3, zorder=0)
        ratio_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(FP_LABEL)
        ax.set_title(lv.capitalize(), loc="center")
        pf.panel_label(ax, letter)
    axs[0].set_ylabel("Share of relatives found\n(mean of 5,713 queries)")
    handles = [Line2D([], [], color=TOOLS[n][1], linestyle=TOOLS[n][2], linewidth=1, label=TOOLS[n][0]) for n in tools]
    present = {alphabet_size_group(kmerseek_parts(n)[1]) for n in kmerseek}
    for g, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        if g in present:
            size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
            handles.append(Line2D([], [], color=GROUP_COLOUR[g], linewidth=0.5, alpha=0.8,
                                  label=f"kmerseek {VERSION_LABEL[version]}, alphabet with {size}"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    pf.save(fig, FIGURES / f"scope40_fp_per_query_tools_and_kmerseek_{OUT_SUFFIX or version}")
    plt.close(fig)
    return len(kmerseek), len(tools)


# The two kmerseek 0.6.0 searches whose lines stand apart in figure 2. Each entry:
# label, the reported E-value where the pointer touches the line, label position, alignment.
CHECK_LABELS = {
    "gbmr4.k13.c_max": ("gbmr4, k=13", 10.0, (25, 0.006), "left"),
    "hp_lehninger_hpc3.k15.c2": ("hp_lehninger_hpc3,\nk=15", 177.8279410038923, (22, 420), "right"),
}


def draw_check(checks, version="v050"):
    """Figure 2: reported E-value cut-off against different-fold hits per query.
    For 0.6.0 only the first panel: there are no curves ranked by the other two E-values."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    panels = [("", "Region E-value\n(the column hits are ranked by)"),
              ("region_ka_evalue", "Extended regions only\n(Karlin-Altschul E-value)"),
              ("region_run_evalue", "Longest exact run only\n(run E-value)")]
    if version == "v050":
        fig, axs = pf.figure(pf.TWO_COLUMN_MM, 72, ncols=3)
        legend_ncol = 3
    else:
        panels = panels[:1]
        fig, ax = pf.figure(pf.ONE_COLUMN_MM, 100, ncols=1)
        axs = [ax]
        legend_ncol = 2
    line = np.array([1e-4, 1e4])
    n_drawn = {}
    labels = dict(CHECK_LABELS) if version == "v060" else {}
    for ax, (col, title), letter in zip(axs, panels, "abc"):
        ax.fill_between(line, line * 0.5, line * 2, color="#e6e6e6", linewidth=0, zorder=0)
        ax.plot(line, line, color="black", linewidth=0.5, zorder=1)
        n = 0
        for (name,), d in checks.group_by("name", maintain_order=True):
            search, c = split_name(name)
            if c != col:
                continue
            d = d.filter(pl.col("n_fp") >= MIN_FP)
            if not d.height:
                continue
            n += 1
            ax.plot(d["reported_evalue"], d["measured_fp_per_query"], linewidth=0.5, alpha=0.8, zorder=2,
                    color=GROUP_COLOUR[alphabet_size_group(kmerseek_parts(search)[1])])
            if search.removeprefix("kmerseek.") in labels:
                text, at_x, xytext, ha = labels.pop(search.removeprefix("kmerseek."))
                at_y = d.filter((pl.col("reported_evalue") / at_x - 1).abs() < 1e-6)["measured_fp_per_query"].item()
                ax.annotate(text, (at_x, at_y), xytext=xytext, ha=ha, va="center", zorder=3,
                            arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": "black", "shrinkA": 1, "shrinkB": 0})
        n_drawn[col] = n
        for a in (ax.set_xscale, ax.set_yscale):
            a("log")
        ax.set_xlim(0.001, 1000)
        ax.set_ylim(0.001, 1000)
        ax.set_xticks(X_TICKS, X_LABELS)
        ax.set_yticks(X_TICKS, X_LABELS)
        ax.minorticks_off()
        ax.set_aspect("equal")
        ax.set_xlabel("Reported E-value cut-off")
        ax.set_title(title, loc="center")
        if len(panels) > 1:
            pf.panel_label(ax, letter)
    assert not labels, f"no line drawn for these labelled searches: {sorted(labels)}"
    axs[0].set_ylabel(f"{FP_LABEL}\nat or below the cut-off")
    handles = [Line2D([], [], color="black", linewidth=0.5, label="reported = measured"),
               Patch(color="#e6e6e6", label="within 2-fold")]
    present = {alphabet_size_group(kmerseek_parts(split_name(n)[0])[1]) for n in checks["name"].unique()}
    for g, (lo, hi) in enumerate(ALPHABET_SIZE_GROUPS):
        if g in present:
            size = f"{lo} letters" if lo == hi else f"{lo} to {hi} letters"
            handles.append(Line2D([], [], color=GROUP_COLOUR[g], linewidth=0.5, label=f"one search, alphabet with {size}"))
    fig.legend(handles=handles, loc="outside upper center", ncol=legend_ncol)
    pf.save(fig, FIGURES / f"scope40_reported_evalue_against_measured_kmerseek_{OUT_SUFFIX or version}")
    plt.close(fig)
    return n_drawn


def draw_by_column(curves):
    """Figure 3: two searches, each ranked by ten score columns."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 78, ncols=2)
    drawn = set()
    for ax, (stem, title), letter in zip(axs, BY_COLUMN_SEARCHES.items(), "ab"):
        for col, (_, colour, ls) in SCORE_COLUMNS.items():
            name = f"kmerseek.{stem}" + (f".by_{col}" if col else "")
            d = curves.filter(pl.col("name") == name)
            if not d.height:
                continue
            drawn.add(col)
            x, y = xy(d, "family")
            # the bit score nearly coincides with the E-value: a wide pale band under it
            width = {"": 1.0, "region_ka_bits": 3.0}.get(col, 0.8)
            ax.plot(x, y, color=colour, linestyle=ls, linewidth=width, alpha=0.6 if col == "region_ka_bits" else 1,
                    zorder={"": 3, "region_ka_bits": 1}.get(col, 2))
        for x in READ_AT:
            ax.axvline(x, color="#dddddd", linewidth=0.3, zorder=0)
        ratio_axis(ax)
        ax.set_ylim(0, None)
        ax.set_xlabel("Different-fold hits per query")
        ax.set_title(f"kmerseek 0.5.0, {title}", loc="center")
        pf.panel_label(ax, letter)
    axs[0].set_ylabel("Share of family members found\n(mean of 5,713 queries)")
    handles = [Line2D([], [], color=c, linestyle=ls, linewidth={"": 1.0, "region_ka_bits": 3.0}.get(col, 0.8),
                      alpha=0.6 if col == "region_ka_bits" else 1, label=lab)
               for col, (lab, c, ls) in SCORE_COLUMNS.items() if col in drawn]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, title="Hits ranked by")
    pf.save(fig, FIGURES / "scope40_fp_per_query_by_score_column_kmerseek_v050")
    plt.close(fig)
    return len(drawn)


def draw_merged(curves, summary):
    """Figure 4: the eight searches merged by reported and by measured E-value."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fam = summary.filter(pl.col("level") == "family")
    singles = fam.filter(pl.col("list").str.starts_with("single.")).sort("mean_sensitivity", descending=True)
    best = singles["list"][0][len("single."):]
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 70, ncols=2)
    for ax, lv, letter in zip(axs, ("family", "superfamily"), "ab"):
        x, y = xy(curves.filter(pl.col("name") == f"kmerseek.{best}"), lv)
        ax.plot(x, y, color=pf.GREY, linewidth=1, zorder=1)
        for seed in (2, 3):  # the other two random splits, thin, under seed 1
            d = curves.filter(pl.col("name") == f"merged_measured_seed{seed}")
            if d.height:
                x, y = xy(d, lv)
                ax.plot(x, y, color=MERGED["merged_measured_seed1"][1], linewidth=0.4, alpha=0.6, zorder=2)
        for name, (_, colour, ls) in MERGED.items():
            x, y = xy(curves.filter(pl.col("name") == name), lv)
            ax.plot(x, y, color=colour, linestyle=ls, linewidth=1, zorder=3)
        for x in READ_AT:
            ax.axvline(x, color="#dddddd", linewidth=0.3, zorder=0)
        ratio_axis(ax)
        ax.set_ylim(0, None)
        ax.set_xlabel("Different-fold hits per query")
        ax.set_title("Family" if lv == "family" else "Superfamily", loc="center")
        pf.panel_label(ax, letter)
    axs[0].set_ylabel("Share of relatives found\n(mean of 5,713 queries)")
    handles = [Line2D([], [], color=pf.GREY, linewidth=1, label=f"best single search ({best.replace('.', ', ')})")]
    handles += [Line2D([], [], color=c, linestyle=ls, linewidth=1, label=lab) for lab, c, ls in MERGED.values()]
    handles.append(Line2D([], [], color=MERGED["merged_measured_seed1"][1], linewidth=0.4, alpha=0.6,
                          label="the same, two other random splits"))
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    pf.save(fig, FIGURES / "scope40_fp_per_query_eight_searches_merged_kmerseek_v050")
    plt.close(fig)
    return best


def main():
    global CURVES, AT, CHECK, LEVELS, FP_LABEL, OUT_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--fp", type=Path)
    ap.add_argument("--merged", type=Path)
    ap.add_argument("--version", choices=sorted(VERSION_LABEL), default="v050",
                    help="kmerseek version of the curves: v050 (default) or v060")
    ap.add_argument("--fp-rule", choices=["different-fold", "different-superfamily"], default="different-fold",
                    help="the rule the curves in --fp were made with (scope40_curves.py --fp-rule); "
                    "different-superfamily only with --version v060")
    a = ap.parse_args()
    if a.fp_rule == "different-superfamily" and a.version != "v060":
        ap.error("--fp-rule different-superfamily needs --version v060")
    if a.version == "v060":
        if a.merged is not None:
            ap.error("--merged is not read with --version v060")
        sfx = "v060" if a.fp_rule == "different-fold" else "v060_sf_rule"
        CURVES = TABLES / f"scope40_fp_per_query_curves_{sfx}.tsv"
        AT = TABLES / f"scope40_fp_per_query_at_{sfx}.tsv"
        CHECK = TABLES / f"scope40_evalue_check_{sfx}.tsv"
        OUT_SUFFIX = sfx
    if a.fp_rule == "different-superfamily":
        LEVELS = ["family", "superfamily"]
        FP_LABEL = "Different-superfamily hits per query"
    if a.collect:
        curves, checks, summary = collect(a.fp, a.merged if a.version == "v050" else None)
    else:
        curves = pl.read_csv(CURVES, separator="\t", schema_overrides={"worst_score_in_list": pl.Float64})
        checks = pl.read_csv(CHECK, separator="\t")
        summary = pl.read_csv(MERGE, separator="\t") if a.version == "v050" else None
    if a.version == "v060":  # the 0.6.0 make targets differ in whether they write the tools' curves
        missing = [n for n in TOOLS if n not in set(curves["name"].unique())]
        assert not missing, f"no curve for these tools in the 0.6.0 curves: {missing}"
    at = read_at(curves)
    pf.use_style()
    print("figure 1: kmerseek searches and tools drawn:", draw_tools(curves, a.version))
    print("figure 2: searches drawn per panel:", draw_check(checks, a.version))
    if a.version == "v050":
        print("figure 3: score columns drawn:", draw_by_column(curves))
        print("figure 4: best single search:", draw_merged(curves, summary))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, fmt_str_lengths=60, tbl_width_chars=200):
        own = at.filter(~pl.col("name").str.contains(".by_", literal=True))
        print(own.pivot(on="fp_per_query", index="name", values="sensitivity_family").sort("1.0", descending=True))
        if summary is not None:
            print(summary)
        one = checks.filter((pl.col("reported_evalue") - 1.0).abs() < 1e-9).select(
            "name", "n_fp", pl.col("measured_fp_per_query").alias("measured_at_reported_1"))
        print(one.sort("measured_at_reported_1"))


if __name__ == "__main__":
    main()
