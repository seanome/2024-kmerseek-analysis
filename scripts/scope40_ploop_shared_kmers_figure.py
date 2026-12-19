"""SCOPe40: where the shared k-mers fall in the 844 P-loop pairs that only kmerseek finds.

The 844 pairs are true pairs in SCOP superfamily c.37.1 (P-loop NTP hydrolases) that
kmerseek ranks above its first false positive and none of seven other tools does. The
P-loop motif is the pattern [AG]-x(4)-G-K-[ST], 8 residues. A shared k-mer is a k-mer the
two sequences have in common, in the alphabet and k of a kmerseek search that found the pair.

Inputs
  tables/scope40_ploop_pairs_summary.tsv   one row per pair
  tables/scope40_ploop_shared_kmers.tsv    one row per pair, search and shared k-mer position

Outputs
  figures/scope40_ploop_shared_kmers.{svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "notebooks"))
import pubfig as pf  # noqa: E402

SUMMARY = REPO / "tables" / "scope40_ploop_pairs_summary.tsv"
KMERS = REPO / "tables" / "scope40_ploop_shared_kmers.tsv"
FIGURE = REPO / "figures" / "scope40_ploop_shared_kmers"
MOTIF_LEN = 8
WINDOW = 60  # aa shown on each side of the motif start in panel b
EXAMPLES = [
    ("d1fnna2", "d1c4oa1", "CDC6, N-domain"),
    ("d1gkya_", "d1np6a_", "guanylate kinase"),
    ("d1zp6a1", "d2ixea_", "hypothetical protein Atu3015"),
    ("d4ixna1", "d1htwa_", "YjiA, N-terminal domain"),
    ("d2gj8a_", "d1t9ha2", "E. coli GTPase domain (automated match)"),
    ("d1lv7a_", "d4pj3a3", "FtsH AAA domain"),
]
ON_MOTIF = "Shared k-mer on the P-loop motif in both proteins"
ELSEWHERE = "Motif in both proteins, shared k-mers elsewhere"
NO_MOTIF = "Motif pattern not found in one or both proteins"


def pair_counts(summary, expected=(625, 68, 151)):
    both = pl.col("q_walker_a_start").is_not_null() & pl.col("t_walker_a_start").is_not_null()
    on_motif = summary.filter(pl.col("shared_kmer_on_walker_a_in_both")).height
    elsewhere = summary.filter(both & ~pl.col("shared_kmer_on_walker_a_in_both")).height
    no_motif = summary.filter(~both).height
    if expected is not None:
        assert (on_motif, elsewhere, no_motif) == expected
    assert on_motif + elsewhere + no_motif == summary.height
    return {ON_MOTIF: on_motif, ELSEWHERE: elsewhere, NO_MOTIF: no_motif}


def draw(summary, kmers, expected=(625, 68, 151), example_reference=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    pf.use_style()
    blue, vermillion = pf.OKABE_ITO["blue"], pf.OKABE_ITO["vermillion"]
    light_blue = tuple(0.75 + 0.25 * c for c in to_rgb(blue))
    fills = {ON_MOTIF: pf.OKABE_ITO["bluish_green"], ELSEWHERE: pf.OKABE_ITO["orange"], NO_MOTIF: pf.GREY}
    small = plt.rcParams["xtick.labelsize"]

    fig = plt.figure(figsize=(pf.TWO_COLUMN_MM * pf.MM, 120 * pf.MM), layout="constrained")
    # two rows laid out separately, so the long row labels of panel c do not push panels a and b right
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 2.3])
    ax_a, ax_b = top.subplots(1, 2, width_ratios=[1, 1.25])
    ax_c = bottom.subplots()

    # a: the 844 pairs in three groups
    counts = pair_counts(summary, expected)
    left = 0
    for label, n in counts.items():
        ax_a.barh(0, n, left=left, height=0.5, color=fills[label], linewidth=0)
        ax_a.text(left + n / 2, 0, str(n), ha="center", va="center", fontsize=6,
                  color="white" if label == ON_MOTIF else "black")
        left += n
    ax_a.set_xlim(0, left)
    ax_a.set_ylim(-1, 1)
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xticks([0, 200, 400, 600, 844] if expected is not None else np.linspace(0, left, 5).round().astype(int))
    ax_a.set_xlabel("P-loop pairs only kmerseek finds (n)")
    pf.panel_label(ax_a, "a", dx_pt=-10)

    # b: start of each shared k-mer relative to the motif start, in the query
    both = kmers.drop_nulls(["q_walker_a_start", "t_walker_a_start"])
    offset = (both["q_start"] - both["q_walker_a_start"]).to_numpy()
    hist, edges = np.histogram(offset[np.abs(offset) <= WINDOW], bins=np.arange(-WINDOW, WINDOW + 2))
    beyond = int((np.abs(offset) > WINDOW).sum())
    assert hist.sum() + beyond == both.height
    ax_b.axvspan(0, MOTIF_LEN, color=light_blue, linewidth=0, zorder=0)
    ax_b.stairs(hist, edges, color=vermillion, linewidth=0.8)
    ax_b.set_xlim(-WINDOW, WINDOW + 1)
    ax_b.set_ylim(0, None)
    ax_b.set_xticks(range(-WINDOW, WINDOW + 1, 20))
    ax_b.set_xlabel("Shared k-mer start in the query,\nrelative to the P-loop motif start (aa)")
    ax_b.set_ylabel("Shared k-mers (n)")
    ax_b.text(0.03, 0.95, f"n beyond ±{WINDOW} aa: {beyond} of {both.height}", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=6)
    pf.panel_label(ax_b, "b")

    # c: six pairs, each protein a line, the motif a box on it, shared k-mers above it
    rows = {(r["query"], r["target"]): r for r in summary.iter_rows(named=True)}
    eligible = set(rows)
    if example_reference is not None:
        for r in example_reference.iter_rows(named=True):
            rows.setdefault((r["query"], r["target"]), r)
    longest = max(max(rows[q, t]["q_len"], rows[q, t]["t_len"]) for q, t, _ in EXAMPLES)
    yticks, ylabels = [], []
    for i, (q, t, name) in enumerate(EXAMPLES):
        r = rows[q, t]
        if (q, t) not in eligible:
            ax_c.text(0, -2.7 * i + 0.65, "Original example: not a 0.6-only pair", fontsize=6)
        k = kmers.filter((pl.col("query") == q) & (pl.col("target") == t))
        for side, y in (("q", -2.7 * i), ("t", -2.7 * i - 1)):
            ax_c.plot([0, r[f"{side}_len"]], [y, y], color="black", linewidth=0.6, solid_capstyle="butt", zorder=1)
            ax_c.add_patch(Rectangle((r[f"{side}_walker_a_start"], y - 0.17), MOTIF_LEN, 0.34,
                                     facecolor=blue, linewidth=0, zorder=2))
            for start, klen in k.select(f"{side}_start", "k").unique().iter_rows():
                ax_c.add_patch(Rectangle((start, y + 0.24), klen, 0.3, facecolor=vermillion, linewidth=0, zorder=3))
            ax_c.text(longest + 12, y, r[f"{side}_walker_a"], family="monospace", fontsize=6, va="center", ha="left")
            yticks.append(y)
            ylabels.append(f"{name}  {q}  {r['q_sccs']}" if side == "q" else f"{t}  {r['t_sccs']}")
    ax_c.text(longest + 12, 1.0, "P-loop motif residues", fontsize=small, va="center", ha="left")
    ax_c.set_xlim(0, longest + 60)
    ax_c.set_ylim(-2.7 * (len(EXAMPLES) - 1) - 1.6, 1.4)
    ax_c.set_xticks(range(0, longest + 1, 50))
    ax_c.spines["bottom"].set_bounds(0, longest)
    ax_c.set_xlabel("Position in the domain (aa)", x=0.5 * longest / (longest + 60))
    ax_c.set_yticks(yticks, ylabels)
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    pf.panel_label(ax_c, "c", dx_pt=-10)

    handles = [
        Line2D([], [], color="black", linewidth=0.6, label="Protein domain"),
        Patch(facecolor=blue, linewidth=0, label=f"P-loop motif, {MOTIF_LEN} residues"),
        Patch(facecolor=vermillion, linewidth=0, label="Shared k-mer"),
    ] + [Patch(facecolor=c, linewidth=0, label=f"Pairs: {lab[0].lower()}{lab[1:]}") for lab, c in fills.items()]
    # matplotlib fills a legend column by column: interleave so the marks read along the first row
    handles = [h for column in zip(handles[:3], handles[3:]) for h in column]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    pf.save(fig, FIGURE)
    plt.close(fig)


def main():
    summary = pl.read_csv(SUMMARY, separator="\t")
    kmers = pl.read_csv(KMERS, separator="\t")
    print(pair_counts(summary))
    on_both = pl.col("overlaps_walker_a_in_query") & pl.col("overlaps_walker_a_in_target")
    with pl.Config(tbl_rows=200, tbl_width_chars=160):
        for q, t, name in EXAMPLES:
            print(q, t, name)
            print(kmers.filter((pl.col("query") == q) & (pl.col("target") == t) & on_both)
                  .select("setting", "q_start", "t_start", "q_residues", "t_residues").sort("q_start", "setting"))
    draw(summary, kmers)


if __name__ == "__main__":
    main()
