"""SCOPe40: which queries does a kmerseek search find, by SCOPe class, and does it find any
that Foldseek and TEA both miss?

Tests an older figure ("KmerSeek HP k=27 Unique Hits", 233 queries found only by the
hydrophobic-polar search, class c over-represented) against the kmerseek 0.4.0 results.

A query counts as found, at a level, when at least one true relative at that level is ranked
above the first hit from a different fold (per-query sensitivity above 0). For kmerseek that is
`sensitivity_possible` in the per-query tables; for Foldseek, MMseqs2 and TEA it is the FAM or
SFAM column of the per-query files published with the TEA paper.

Inputs
  ~/data/scope/results-scope40-hitlists/*.per_query.parquet, copied on 2026-12-04 from
  Sherlock /scratch/users/olgabot/scope/results-scope40-hitlists/kmerseek (written 2026-10-17).
  data/tea_scope40_rocx_files/{foldseek,mmseqs,tea_all}.rocx (in the repo).

Outputs
  tables/scope40_v040_queries_found_by_class.tsv
  figures/scope40_v040_queries_found_by_class.{pdf,svg,png}

  --collect   read the inputs and rewrite the table; without it, redraw from the table.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
HITS = Path.home() / "data/scope/results-scope40-hitlists"
ROCX = REPO / "data/tea_scope40_rocx_files"
TABLE = REPO / "tables/scope40_v040_queries_found_by_class.tsv"
FIGURE = REPO / "figures/scope40_v040_queries_found_by_class"

# label -> per-query file stem. The shuffled row is the same HP search with each query's
# residues shuffled (pairs of neighbours kept), so its finds are what chance gives.
KMERSEEK = {
    "kmerseek hp_thomas_dill2 k16": "kmerseek.hp_thomas_dill2.k16.c2",
    "kmerseek hp_thomas_dill2 k18": "kmerseek.hp_thomas_dill2.k18.c2",
    "kmerseek hp_thomas_dill2 k16, shuffled queries": "kmerseek_shuffled.hp_thomas_dill2.k16.c2",
    "kmerseek hsdm17 k4": "kmerseek.hsdm17.k4.c_max",
}
LEVELS = {"family": "FAM", "superfamily": "SFAM"}


def read_rocx(name):
    path = ROCX / f"{name}.rocx"
    sep = "\t" if "\t" in path.open().readline() else ","
    return pl.read_csv(path, separator=sep)


def collect():
    fs = read_rocx("foldseek")
    queries = fs.select("NAME", scope_class=pl.col("SCOP").str.slice(0, 1))
    found = {}  # (search, level) -> frame NAME, found
    for tool, name in [("Foldseek", "foldseek"), ("TEA", "tea_all"), ("MMseqs2", "mmseqs")]:
        d = read_rocx(name)
        for level, col in LEVELS.items():
            found[tool, level] = d.select("NAME", found=pl.col(col) > 0)
    for label, stem in KMERSEEK.items():
        d = pl.read_parquet(HITS / f"{stem}.per_query.parquet")
        for level in LEVELS:
            found[label, level] = d.filter(pl.col("level") == level).select(
                NAME="query", found=pl.col("sensitivity_possible") > 0)
    rows = []
    for (search, level), d in found.items():
        both = (queries.join(d, on="NAME", how="left")
                .join(found["Foldseek", level].rename({"found": "fs"}), on="NAME", how="left")
                .join(found["TEA", level].rename({"found": "tea"}), on="NAME", how="left")
                .fill_null(False))
        per = both.group_by("scope_class").agg(
            n_queries=pl.len(),
            n_found=pl.col("found").sum(),
            n_found_missed_by_foldseek_and_tea=(pl.col("found") & ~pl.col("fs") & ~pl.col("tea")).sum(),
        ).sort("scope_class")
        rows.append(per.with_columns(search=pl.lit(search), level=pl.lit(level)))
    out = pl.concat(rows).with_columns(
        pct_of_all_queries=(100 * pl.col("n_queries") / pl.col("n_queries").sum().over("search", "level")).round(2),
        pct_of_found=(100 * pl.col("n_found") / pl.col("n_found").sum().over("search", "level")).round(2),
        pct_of_class_found=(100 * pl.col("n_found") / pl.col("n_queries")).round(2),
    ).select("search", "level", "scope_class", "n_queries", "n_found", "pct_of_all_queries",
             "pct_of_found", "pct_of_class_found", "n_found_missed_by_foldseek_and_tea")
    TABLE.parent.mkdir(exist_ok=True)
    out.write_csv(TABLE, separator="\t")
    print(f"wrote {TABLE} ({out.height} rows)")


def draw():
    sys.path.insert(0, str(REPO / "notebooks"))
    import pubfig as pf
    pf.use_style()
    t = pl.read_csv(TABLE, separator="\t").filter(pl.col("level") == "superfamily")
    classes = sorted(t["scope_class"].unique())
    series = [  # label in the table, legend text, colour, marker
        (None, "all 5 713 queries", pf.GREY, "_"),
        ("Foldseek", "found by Foldseek", pf.OKABE_ITO["vermillion"], "s"),
        ("TEA", "found by TEA", pf.OKABE_ITO["bluish_green"], "D"),
        ("kmerseek hsdm17 k4", "found by kmerseek, 17 letters (hsdm17, k = 4)", pf.OKABE_ITO["sky_blue"], "o"),
        ("kmerseek hp_thomas_dill2 k16", "found by kmerseek, hydrophobic-polar (hp_thomas_dill2, k = 16)",
         pf.OKABE_ITO["blue"], "o"),
    ]
    fig, (ax, bx) = pf.figure(pf.TWO_COLUMN_MM, 70, ncols=2, gridspec_kw={"width_ratios": [1.5, 1]})
    x = range(len(classes))
    for label, text, colour, marker in series:
        d = t.filter(pl.col("search") == (label or "Foldseek")).sort("scope_class")
        y = d["pct_of_all_queries" if label is None else "pct_of_found"]
        ax.plot(x, y, linestyle="none", marker=marker, color=colour, label=text,
                markersize=9 if marker == "_" else 3.5, markeredgewidth=1.2 if marker == "_" else 0.4)
    ax.set_xticks(list(x), classes)
    ax.set_xlabel("SCOPe class of the query")
    ax.set_ylabel("Share of each set in this class (%)")
    ax.set_ylim(0, 50)
    ax.grid(axis="x", linewidth=0.3, color="#dddddd")
    counts = [(text.replace("found by ", ""), t.filter(pl.col("search") == label)["n_found_missed_by_foldseek_and_tea"].sum(),
               t.filter(pl.col("search") == label)["n_found"].sum(), colour)
              for label, text, colour, _ in series[3:]]
    shuf = t.filter(pl.col("search") == "kmerseek hp_thomas_dill2 k16, shuffled queries")
    counts.append(("kmerseek, hydrophobic-polar,\nshuffled queries", shuf["n_found_missed_by_foldseek_and_tea"].sum(),
                   shuf["n_found"].sum(), pf.GREY))
    names = [c[0].replace("kmerseek, ", "kmerseek,\n").replace(" (", "\n(") for c in counts]
    bx.plot([c[1] for c in counts], range(len(counts)), linestyle="none", marker="o", markersize=3.5,
            color="black")
    for i, c in enumerate(counts):
        bx.text(c[1] + 6, i, f"{c[1]} of {c[2]} queries found", va="center", fontsize=6)
    bx.axvline(233, color=pf.OKABE_ITO["orange"], linewidth=1, linestyle="--")
    bx.text(228, len(counts) - 0.45, "older figure: 233", color="black", ha="right", fontsize=6)
    bx.set_yticks(range(len(counts)), names)
    bx.set_ylim(-0.6, len(counts) - 0.2)
    bx.set_xlim(-10, 260)
    bx.set_xlabel("Queries found that Foldseek and TEA both miss (n)")
    pf.shared_legend(fig, ncol=2)
    for a, letter in zip((ax, bx), "ab"):
        pf.panel_label(a, letter)
    pf.save(fig, FIGURE)
    print(f"wrote {FIGURE}.pdf .svg .png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true")
    if p.parse_args().collect:
        collect()
    draw()
