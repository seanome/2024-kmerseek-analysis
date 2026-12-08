"""SCOPe40: true pairs that kmerseek ranks above its first false positive and no other tool does.

A pair is a query and a target in the same family, superfamily or fold. A search "finds" it
when it ranks the target above the query's first different-fold hit. For each of the 16
kmerseek 0.4.0 settings scored by the hit-list pipeline, this counts the pairs it finds that
none of the seven other tools finds (Foldseek, Foldseek-TM, 3Di sensitive and exact, TEA
sensitive and exact, MMseqs2 -s 7.5). The same count for the shuffled queries (dipeptide
counts kept, seed 1) says how many such pairs come up by chance: a shuffled query's top
hit is sometimes in the real query's fold.

Inputs (--collect, a folder copied from Sherlock
/scratch/users/olgabot/scope/results-scope40-hitlists)
  kmerseek/kmerseek.<setting>.hits_to_first_fp.parquet and kmerseek_shuffled.<setting>...
  scored/{tea_sensitive,tea_exact}.default.real..., mmseqs2_seqseq.s7.5.real...
  --structure  folder of fixed.<tool>.hits_to_first_fp.parquet: the 2026-12-06 structure hit
               lists rescored with the two-chain domain names corrected

Outputs
  tables/scope40_kmerseek_only_pairs.tsv
  figures/scope40_kmerseek_only_pairs.{svg,png}
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402
from figure_utils import ALPHABET_SIZE_GROUPS, alphabet_size_group  # noqa: E402

TABLE = REPO / "tables" / "scope40_kmerseek_only_pairs.tsv"
FIGURE = REPO / "figures" / "scope40_kmerseek_only_pairs"
LEVELS = ["family", "superfamily", "fold"]


def true_pairs(path):
    return (pl.read_parquet(path).filter(pl.col("label").is_in(LEVELS))
            .select("query", "target", "label").unique(["query", "target"]))


def collect(folder, structure):
    tools = [structure / f"fixed.{t}.hits_to_first_fp.parquet"
             for t in ("foldseek", "foldseek_tm", "3di_sensitive", "3di_exact")]
    tools += [folder / "scored" / f"{t}.real.hits_to_first_fp.parquet"
              for t in ("tea_sensitive.default", "tea_exact.default", "mmseqs2_seqseq.s7.5")]
    by_tools = pl.concat([true_pairs(f) for f in tools]).select("query", "target").unique()
    rows = []
    files = sorted((folder / "kmerseek").glob("kmerseek.*.hits_to_first_fp.parquet"))
    assert len(files) == 16, len(files)
    for f in files:
        setting = f.name.removeprefix("kmerseek.").removesuffix(".hits_to_first_fp.parquet")
        shuffled = f.with_name(f.name.replace("kmerseek.", "kmerseek_shuffled.", 1))
        for queries, path in (("real", f), ("shuffled", shuffled)):
            found = true_pairs(path)
            only = found.join(by_tools, on=["query", "target"], how="anti")
            for lv in LEVELS:
                rows.append(dict(setting=setting, alphabet=setting.split(".")[0], queries=queries, level=lv,
                                 pairs_found=(found["label"] == lv).sum(),
                                 pairs_no_other_tool_finds=(only["label"] == lv).sum(),
                                 pairs_found_by_any_other_tool=by_tools.height))
    out = pl.DataFrame(rows)
    out.write_csv(TABLE, separator="\t")
    return out


def draw(t):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pf.use_style()
    colours = [pf.OKABE_ITO[c] for c in ("orange", "bluish_green", "blue", "reddish_purple")]
    real = t.filter(pl.col("queries") == "real")
    order = (real.filter(pl.col("level") == "superfamily").sort("pairs_no_other_tool_finds")["setting"].to_list())
    pos = {s: i for i, s in enumerate(order)}
    fig, axs = pf.figure(pf.TWO_COLUMN_MM, 80, ncols=3, sharey=True)
    for ax, lv, letter in zip(axs, LEVELS, "abc"):
        x = t.filter(pl.col("level") == lv)
        for q, kw in (("shuffled", dict(facecolors="none", linewidths=0.6)), ("real", dict(linewidths=0))):
            d = x.filter(pl.col("queries") == q)
            c = [colours[alphabet_size_group(a)] for a in d["alphabet"]]
            ax.scatter(d["pairs_no_other_tool_finds"], [pos[s] for s in d["setting"]], s=14,
                       **({"edgecolors": c} if q == "shuffled" else {"c": c}), **kw, zorder=3)
        ax.set_xlim(0, 275)
        ax.set_xlabel(f"True pairs no other tool finds,\n{lv} level (n)")
        ax.yaxis.grid(True, color="#e3e3e3", linewidth=0.3, zorder=0)
        ax.set_axisbelow(True)
        pf.panel_label(ax, letter, dx_pt=-4)
    axs[0].set_yticks(list(pos.values()), [s.replace(".", ", ").replace(", k", ", k=") for s in pos])
    axs[0].set_ylabel("kmerseek 0.4.0 search (alphabet, k, setting)")
    handles = [
        Line2D([], [], marker="o", color=pf.GREY, linestyle="", markersize=4, label="Real queries"),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=pf.GREY, markeredgewidth=0.6,
               linestyle="", markersize=4, label="Shuffled queries (found by chance)"),
    ] + [Line2D([], [], marker="s", color=c, linestyle="", markersize=4,
                label=f"{lo} letters" if lo == hi else f"{lo} to {hi} letters")
         for c, (lo, hi) in zip(colours, ALPHABET_SIZE_GROUPS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=6)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", type=Path)
    ap.add_argument("--structure", type=Path)
    a = ap.parse_args()
    t = collect(a.collect, a.structure) if a.collect else pl.read_csv(TABLE, separator="\t")
    draw(t)
    with pl.Config(tbl_rows=40, tbl_width_chars=160):
        print(t.pivot(on=["queries", "level"], index="setting", values="pairs_no_other_tool_finds"))


if __name__ == "__main__":
    main()
