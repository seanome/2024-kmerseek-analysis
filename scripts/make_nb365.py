#!/usr/bin/env python3
"""Generate notebooks/365_cys_frameworks_phylum_run_cys2_vs_phmmer_regex_swissprot.ipynb."""

import json
from pathlib import Path

cells = []


def md(source):
    cells.append(
        {
            "cell_type": "markdown",
            "id": f"md-{len(cells):02d}",
            "metadata": {},
            "source": source.strip().splitlines(keepends=True),
        }
    )


def code(source):
    cells.append(
        {
            "cell_type": "code",
            "id": f"code-{len(cells):02d}",
            "execution_count": None,
            "metadata": {"jupyter": {"source_hidden": True}},
            "outputs": [],
            "source": source.strip("\n").splitlines(keepends=True),
        }
    )


md(r"""
# 365. Cysteine-framework phylum run: kmerseek `cys2` against phmmer and a cysteine-spacing regex, Arthropoda, Cnidaria and Mollusca queries, full Swiss-Prot

**Question.** A disulfide-rich peptide is a short secreted peptide (10 to 60 residues here)
held in shape by two or more disulfide bonds. Its cysteine framework is the pattern of
cysteine positions (`C-C-CC-C-C`). For a venom peptide from one phylum, searched against
all of Swiss-Prot with that phylum removed, does kmerseek's `cys2` alphabet (two letters:
cysteine, and every other residue) put more toxins in the top 10 hits than a regular
expression built from the cysteine spacing alone, and more than phmmer?

**Why now.** [Notebook 297](297_cys_frameworks_phylum_run_cys_hp3_vs_phmmer_regex_swissprot.ipynb)
([PR 168](https://github.com/seanome/2024-kmerseek-analysis/pull/168)) scored the other
cysteine alphabet, `cys_hp3`, on this run and found it below the regex at every k in every
phylum. It named the `cys2` run as the remaining test. That run finished on 2026-10-18 and
was not scored until this notebook.

**Decision rule**, written on 2026-12-13 before any `cys2` hit of the full run was scored.
Seen before writing it: the pilot's numbers (notebook 296: `cys2` k16 5.03 toxins in the
top 10 against 4.75 for the regex with each gap allowed to differ by 2, on 59 Cnidaria
queries and a reference that was 27.5% toxins), the sizes of the 15 hit files, and the
first row of one of them. The rule is notebook 297's, unchanged.

The measure is the number of toxins among a query's top 10 hits, averaged over queries (a
query with no hits counts as 0). Higher is better; chance is 10 times the reference's
toxin share.

- "A `cys2` setting beats the slack-2 regex" means: on all queries pooled, the 95% interval
  of the per-query difference (kmerseek minus regex, queries resampled) lies above 0,
  **and** the kmerseek mean is above the regex mean in at least 2 of the 3 phyla.
- If some `cys2` setting beats the slack-2 regex, the k-mers add something the cysteine
  spacing does not, and that k is the one to carry into the toxin-precursor kill test as
  its C-or-not-C setting. Five k are scored, so one win out of five is reported with the
  other four beside it, not alone.
- If the interval of the difference lies below 0 for every `cys2` setting, neither
  cysteine alphabet adds anything beyond the cysteine spacing on this measure, and this
  line of work (top-10 toxin retrieval by cysteine alphabet) stops.
- Anything in between: undecided, reported as undecided.

**Data.** The phylum run on Sherlock (`nextflow-runs/cys-frameworks/run-phylum`), `cys2`
part: Nextflow head job 48340073, finished 2026-10-18, image
`olgabot/kmerseek:2026-10-17-cys-frameworks-05b4131` (kmerseek 05b4131, branch
`olgabot/cys-runs-040-ka-bins`), searches run with the low-complexity mask, which drops
the one k-mer with no cysteine in it.

- **Queries and target database:** the same as notebook 297. Mature peptides from
  `tables/cys_frameworks/queries.csv`; Swiss-Prot with every entry of the query's phylum
  removed. A hit counts as correct when the target carries UniProt's Toxin keyword
  (KW-0800). The counts are in the first table below.
- **Tools, all on the same queries and the same target database:**
  - kmerseek `cys2` at every k of 12, 16, 20, 24 and 28 whose hit files were reduced for
    all three phyla (the first code cell prints which);
  - kmerseek `cys_hp3` k11, the best `cys_hp3` setting of notebook 297, for comparison;
  - phmmer, every hit up to E-value 1,000, cut here at 10;
  - the regular expression each query's cysteine spacing implies, exact (slack 0) or with
    each gap allowed to differ by up to 2 residues (slack 2).

The `cys2` hit files are 2.6 GB to 1 TB each. `scripts/reduce_cys_framework_hits.py` cuts
each on Sherlock to one row per query and target, then to one row per score group in a
query's top 10 (how many targets are tied, how many are toxins). Jobs are submitted by
`scripts/submit_cys_reduce.py` (`make reduce-cys2`); `make sync-reduced` copies the small
tables to `~/data/cys-frameworks/phylum` (or `$CYS_PHYLUM_DIR`), where this notebook reads
them.
""")

code(r"""
import gzip
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display

sys.path.insert(0, ".")
import cys_framework_utils as cfu
import pubfig as pf

pf.use_style()
pl.Config.set_tbl_rows(60)
pl.Config.set_tbl_width_chars(260)
# Every column of every table is printed, so a number in the text can be read off one.
pl.Config.set_tbl_cols(-1)
pl.Config.set_fmt_str_lengths(60)

DATA = Path(os.environ.get("CYS_PHYLUM_DIR", Path.home() / "data/cys-frameworks/phylum"))
PILOT = Path(os.environ.get("CYS_PILOT_DIR", Path.home() / "data/cys-frameworks/pilot"))
SWISSPROT = Path.home() / "data/cys-frameworks/uniprot_sprot.fasta.gz"
FIG = Path("../figures")
CLADES = ["Arthropoda", "Cnidaria", "Mollusca"]
ALL = "all three phyla"
TOP_N = 10
PHMMER_MAX_EVALUE = 10
CYS2_KSIZES_RUN = [12, 16, 20, 24, 28]


def reduced(c: str, alphabet: str, k: int, kind: str) -> Path:
    return DATA / f"phylum.{c}.{alphabet}.k{k}.{kind}.parquet"


# A k is scored only when its hit file was reduced for all three phyla.
present = {k: [c for c in CLADES if reduced(c, "cys2", k, "per_query_counts").exists()] for k in CYS2_KSIZES_RUN}
KSIZES = [k for k in CYS2_KSIZES_RUN if len(present[k]) == len(CLADES)]
for k in CYS2_KSIZES_RUN:
    if k not in KSIZES:
        print(f"cys2 k{k}: NOT SCORED, reduced tables present for {', '.join(present[k]) or 'no phylum'}; all three are needed")
assert KSIZES, f"no cys2 setting has reduced tables for all three phyla in {DATA}"
SETTINGS = [("cys2", k) for k in KSIZES] + [("cys_hp3", 11)]
KM = [f"kmerseek {a} k{k}" for a, k in SETTINGS]
CYS2 = [f"kmerseek cys2 k{k}" for k in KSIZES]

COLOUR = {"cys2": pf.OKABE_ITO["vermillion"], "cys_hp3": pf.OKABE_ITO["reddish_purple"],
          "phmmer": pf.OKABE_ITO["black"], "regex slack 0": pf.OKABE_ITO["sky_blue"],
          # The comparison this notebook is about is cys2 against the slack-2 regex, so
          # that regex is blue: the two marks the reader compares are never both warm.
          "regex slack 2": pf.OKABE_ITO["blue"], "chance": pf.GREY}
METHODS = KM + [f"phmmer E<={PHMMER_MAX_EVALUE}", "regex slack 0", "regex slack 2"]
LABEL = {**{m: m for m in KM},
         f"phmmer E<={PHMMER_MAX_EVALUE}": f"phmmer, E-value ≤ {PHMMER_MAX_EVALUE}",
         "regex slack 0": "cysteine regex, exact spacing",
         "regex slack 2": "cysteine regex, each gap ±2"}


def method_colour(m: str) -> str:
    return (COLOUR["cys2"] if "cys2" in m else COLOUR["cys_hp3"] if "cys_hp3" in m
            else COLOUR["phmmer"] if "phmmer" in m else COLOUR[m])


def method_rows(methods: list[str]) -> list[float]:
    # y position of each method, top to bottom, with a gap between tool groups.
    group = lambda m: 0 if "cys2" in m else 1 if "cys_hp3" in m else 2 if "phmmer" in m else 3
    y, pos = [], 0.0
    for i, m in enumerate(methods):
        if i and group(m) != group(methods[i - 1]):
            pos += 0.8
        y.append(-pos)
        pos += 1
    return y


clade = {}
rows = []
for c in CLADES:
    truth = set((DATA / f"phylum.{c}.truth.txt").read_text().split())
    reference = set((DATA / f"phylum.{c}.reference_accessions.txt").read_text().split())
    queries = pl.read_csv(DATA / f"phylum.{c}.query_table.tsv", separator="\t")
    counts = pl.read_csv(DATA / f"references/counts.phylum.{c}.tsv", separator="\t").row(0, named=True)
    toxins = truth & reference
    assert queries.height == counts["n_queries"] and len(reference) == counts["n_reference"]
    assert len(toxins) == counts["n_toxins_left"] and set(queries["phylum"]) == {c}
    clade[c] = {"toxins": toxins, "reference": reference, "queries": queries,
                "qids": queries["query_id"].to_list(), "share": len(toxins) / len(reference)}
    rows.append({"query phylum (removed from Swiss-Prot)": c, "n_queries": queries.height,
                 "n_reference": len(reference), "n_toxins_in_reference": len(toxins),
                 "toxin_share": round(len(toxins) / len(reference), 4),
                 "chance_toxins_in_top10": round(TOP_N * len(toxins) / len(reference), 3),
                 **{f"n_queries_shorter_than_k{k}": int((queries["peptide_length"] < k).sum()) for k in KSIZES}})
data_table = pl.DataFrame(rows)
data_table
""")

md(r"""
## 1. What each tool returns

kmerseek's own ranking is whichever key the reduce step wrote, and this notebook reads
that key off each table rather than assuming it. The `ranking` column of the table
below names it per phylum and method, and every kmerseek number here is ranked on it.
Every kmerseek row of that table is the region Poisson score; the region E-value is
what a rerun on kmerseek 0.6.0 or later would write:

- `best_region_evalue`, smallest first: the region E-value, written by a search on
  kmerseek 0.6.0 or later, which falls back to the run E-value and so needs no
  Karlin-Altschul K.
- `best_region_poisson_score`, largest first: minus log10 of the chance of that many
  shared k-mers in the region if the k-mers matched at random, so bigger is stronger.
  This is what a search before 0.6.0 had to rank on, because without region extension it
  wrote no finite region E-value.

Ties go to more shared k-mers either way. phmmer ranks by E-value, smaller first. The
regex gives an unranked set of targets.

The figure shows, per phylum and tool, the toxin share of every hit the tool returned
(each query-target pair counted once), against the toxin share of the reference itself (a
tool that picked targets at random would sit on the grey line). The right edge gives how
many query-target pairs each tool returned. Further right is better, but a share over a
very long list says little about the top of each list; section 2 counts the top 10.
""")

code(r"""
def phmmer_hits(c: str) -> pl.DataFrame:
    rows = []
    for line in open(DATA / f"phmmer/phylum.{c}.phmmer.tbl"):
        if line.startswith("#"):
            continue
        f = line.split()
        rows.append((f[2], f[0].split("|")[1], float(f[4])))
    return (
        pl.DataFrame(rows, schema=["query_id", "target_accession", "evalue"], orient="row")
        .filter(pl.col("target_accession").is_in(list(clade[c]["reference"])))
        .group_by("query_id", "target_accession").agg(pl.col("evalue").min())
        .filter(pl.col("evalue") <= PHMMER_MAX_EVALUE)
        .sort(["query_id", "evalue", "target_accession"])
    )


def regex_hits(c: str, slack: int) -> pl.DataFrame:
    return (pl.read_parquet(DATA / f"phylum.{c}.regex.d{slack}.pairs.parquet")
            .filter(pl.col("target_accession").is_in(list(clade[c]["reference"])))
            .unique(["query_id", "target_accession"]))


# Which column a table is ranked on is read off the table, never assumed. The reducer
# ranked on the region Poisson score, largest first, until 2026-12-14, and on the region
# E-value, smallest first, after it (`RANK_KEY` in scripts/reduce_cys_framework_hits.py).
# A table written by either reducer can therefore be read here, and `ranking` in the
# settings table below says which one each setting carries, so no number in this notebook
# is quoted without the key it was ranked on.
RANK_COLUMN_DESCENDING = {"best_region_evalue": False, "best_region_poisson_score": True}


def rank_key_of(df: pl.DataFrame) -> tuple[list[str], list[bool]]:
    # The table's ranking columns and the sort direction of each, best first. A column has
    # to separate the rows to count: the cys_hp3 tables of notebook 297 carry a
    # `best_region_evalue` of infinity on every row, because a search without region
    # extension writes no finite region E-value, and ranking on it would put every target
    # of a query in one tie. So a column is used only where some row has a real number in
    # it, and the Poisson score is what is left for those tables.
    for column, descending in RANK_COLUMN_DESCENDING.items():
        if column not in df.columns:
            continue
        values = df[column]
        usable = values.len() - values.null_count()
        if values.dtype.is_float():
            usable = int(values.is_finite().sum() or 0)
        if usable:
            # More shared k-mers breaks a tie on the ranking column, as the reducer does.
            return [column, "n_shared_kmers"], [descending, True]
    raise KeyError(
        f"no column of {list(RANK_COLUMN_DESCENDING)} holds a real number in this table, so "
        f"there is nothing to rank on; its columns are {df.columns}"
    )


def kmerseek_groups(c: str, alphabet: str, k: int) -> pl.DataFrame:
    # One row per score group in a query's top 10: targets tied (n), toxins among them (t),
    # targets ranked above (before). cys2 has the reduce script's group table; the cys_hp3
    # tables of notebook 297 hold the pairs, and the groups are counted from them here.
    path = reduced(c, alphabet, k, "top10_groups")
    if path.exists():
        g = pl.read_parquet(path).rename({"n_tied": "n", "n_toxins": "t", "n_before": "before"})
        key, _ = rank_key_of(g)
    else:
        pairs = pl.read_parquet(reduced(c, alphabet, k, "top10"))
        key, _ = rank_key_of(pairs)
        g = (pairs
             .with_columns(toxin=pl.col("target_accession").is_in(list(clade[c]["toxins"])))
             .group_by("query_id", *key, "n_before")
             .agg(n=pl.len(), t=pl.col("toxin").sum()).rename({"n_before": "before"}))
    return g.select("query_id", *key, pl.col("n", "t", "before").cast(pl.Int64)).sort("query_id", "before")


RANKING_OF_TOOL = {"phmmer": "evalue, smallest first", "regex": "none, an unranked set"}

TOOLS = {c: {} for c in CLADES}
overview_rows = []
for c in CLADES:
    toxins = list(clade[c]["toxins"])
    for (a, k), name in zip(SETTINGS, KM):
        groups = kmerseek_groups(c, a, k)
        TOOLS[c][name] = ("kmerseek", groups)
        n = pl.read_parquet(reduced(c, a, k, "per_query_counts"))
        key, descending = rank_key_of(groups)
        overview_rows.append({"phylum": c, "method": name, "n_query_target_pairs": int(n["n_pairs"].sum()),
                              "n_toxin_pairs": int(n["n_toxin_pairs"].sum()), "n_queries_with_hits": n.height,
                              "ranking": f"{key[0]}, {'largest' if descending[0] else 'smallest'} first"})
    TOOLS[c][f"phmmer E<={PHMMER_MAX_EVALUE}"] = ("phmmer", phmmer_hits(c))
    for slack in (0, 2):
        TOOLS[c][f"regex slack {slack}"] = ("regex", regex_hits(c, slack))
    for name in METHODS[len(KM):]:
        tool, hits = TOOLS[c][name]
        overview_rows.append({"phylum": c, "method": name, "n_query_target_pairs": hits.height,
                              "n_toxin_pairs": int(hits["target_accession"].is_in(toxins).sum()),
                              "n_queries_with_hits": hits["query_id"].n_unique(),
                              "ranking": RANKING_OF_TOOL[tool]})
overview = (pl.DataFrame(overview_rows)
            .with_columns(toxin_share_of_all_hits=(pl.col("n_toxin_pairs") / pl.col("n_query_target_pairs")).round(4)))

fig, axs = pf.figure(pf.TWO_COLUMN_MM, 70, ncols=3, sharey=True)
y = method_rows(METHODS)
for ax, c in zip(axs, CLADES):
    sub = overview.filter(pl.col("phylum") == c)
    ax.axvline(clade[c]["share"], color=COLOUR["chance"], lw=1, label="toxin share of the reference")
    for yi, m in zip(y, METHODS):
        r = sub.filter(pl.col("method") == m).row(0, named=True)
        ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
        ax.plot(r["toxin_share_of_all_hits"], yi, "o", color=method_colour(m), ms=3)
        ax.annotate(f"{r['n_query_target_pairs']:,}", (1.0, yi), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=5)
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Toxin share of all hits")
    ax.set_title(f"{c} queries ({len(clade[c]['qids']):,})\nreference {clade[c]['share']:.2%} toxins", fontsize=6)
axs[0].set_yticks(y, [LABEL[m] for m in METHODS])
axs[-1].annotate("query-target pairs", (1.0, 1.0), xycoords="axes fraction", ha="right", va="bottom", fontsize=5)
pf.shared_legend(fig, frameon=False)
pf.save(fig, FIG / "365_toxin_share_of_all_hits_by_tool_cys2_phylum_run_swissprot", formats=("pdf", "png"))
overview
""")

md(r"""
## 2. Toxins among each query's top 10 hits

For each query and tool: how many of the top 10 hits are toxins (0 to 10). Higher is
better. The grey line is chance: 10 entries drawn at random from that reference.

**Ties.** Many targets share one kmerseek score. The table below gives, per phylum and
setting, the largest tied group that reaches into a query's top 10
(`largest_tie_in_top10`); over the settings scored here the largest is in the
Mollusca rows. Cutting a tied group by accession would pick an arbitrary part of it,
so when a tied group crosses the 10th place it adds the number of toxins expected if the
tie were broken at random: the places left times the toxin share of the group. The regex
gives an unranked set, which is one big tie, and the same rule applies to it. Ties for
kmerseek are on its ranking key and the shared k-mer count together, where the key is the
one section 1's table names for that setting; for phmmer, on the E-value. This is the
method of notebooks 296 and 297. The table also gives the median
size of the score group that holds the 10th place, next to the largest group that reaches
the top 10 at all, to show how much of each kmerseek number is a ranked list and how much
is a tie. In the "all three phyla" rows, `largest_tie_in_top10` is the largest of the three
phyla's values, not a pooled average.

The figure shows the mean over queries with a 95% bootstrap interval (queries resampled
with replacement, 10,000 draws), one panel per query phylum and one for all queries
together. In the pooled panel each query keeps its own phylum's reference, and chance is
the mean of the queries' chance levels; Mollusca has 71% of the queries, so it weighs most.

These intervals resample individual queries. Related toxin peptides are not independent,
so the intervals do not measure uncertainty across independent protein families.
""")

code(r"""
def expected_from_groups(groups: pl.DataFrame) -> pl.DataFrame:
    # Expected toxins in each query's top TOP_N, ties broken at random (see the markdown above).
    return (groups
            .with_columns(slots=pl.min_horizontal(pl.col("n"), pl.lit(TOP_N) - pl.col("before")).clip(0))
            .with_columns(v=pl.col("slots") * pl.col("t") / pl.col("n"))
            .group_by("query_id").agg(pl.col("v").sum()))


def groups_of(scored: pl.DataFrame, key: list[str], descending: list[bool]) -> pl.DataFrame:
    return (scored.group_by(["query_id", *key])
            .agg(n=pl.len().cast(pl.Int64), t=pl.col("toxin").sum().cast(pl.Int64))
            .sort(["query_id", *key], descending=[False, *descending])
            .with_columns(before=(pl.col("n").cum_sum() - pl.col("n")).over("query_id")))


def toxins_in_top(c: str, name: str) -> dict[str, float]:
    tool, hits = TOOLS[c][name]
    if tool == "kmerseek":
        per = expected_from_groups(hits)
    else:
        hits = hits.with_columns(toxin=pl.col("target_accession").is_in(list(clade[c]["toxins"])))
        if tool == "regex":
            per = expected_from_groups(groups_of(hits.with_columns(tie=pl.lit(0)), ["tie"], [False]))
        else:
            per = expected_from_groups(groups_of(hits, ["evalue"], [False]))
    got = dict(zip(per["query_id"], per["v"].cast(pl.Float64)))
    return {q: got.get(q, 0.0) for q in clade[c]["qids"]}


per_query = {c: {m: toxins_in_top(c, m) for m in METHODS} for c in CLADES}
# One row per query and method, all phyla: the table every later section reads.
long = pl.DataFrame([{"phylum": c, "query_id": q, "method": m, "toxins_in_top10": v}
                     for c in CLADES for m in METHODS for q, v in per_query[c][m].items()])
chance = {c: TOP_N * clade[c]["share"] for c in CLADES}
chance[ALL] = sum(chance[c] * len(clade[c]["qids"]) for c in CLADES) / sum(len(clade[c]["qids"]) for c in CLADES)
GROUPS = [*CLADES, ALL]


def group_values(group: str, method: str) -> np.ndarray:
    sub = long.filter(pl.col("method") == method)
    if group != ALL:
        sub = sub.filter(pl.col("phylum") == group)
    return sub.sort("phylum", "query_id")["toxins_in_top10"].to_numpy()


def tie_at_tenth(group: str, method: str) -> float:
    # Median number of targets in the score group that holds place 10, over queries with hits.
    sizes = []
    for c in (CLADES if group == ALL else [group]):
        g = TOOLS[c][method][1]
        sizes += g.filter((pl.col("before") < TOP_N) & (pl.col("before") + pl.col("n") >= TOP_N))["n"].to_list()
    return float(np.median(sizes)) if sizes else float("nan")


def largest_tie(group: str, method: str) -> int:
    # Most targets in any one score group reaching a query's top 10, over the queries here.
    sizes = [int(TOOLS[c][method][1]["n"].max() or 0) for c in (CLADES if group == ALL else [group])]
    return max(sizes) if sizes else 0


summary_rows = []
for g in GROUPS:
    for m in METHODS:
        v = group_values(g, m)
        mean, lo, hi = cfu.bootstrap_mean_ci(v)
        summary_rows.append({"queries": g, "method": m, "n_queries": len(v),
                             "mean_toxins_in_top10": round(mean, 3), "ci95_low": round(lo, 3),
                             "ci95_high": round(hi, 3), "times_chance": round(mean / chance[g], 1),
                             "n_queries_no_toxin_in_top10": int((v == 0).sum()),
                             "median_targets_tied_at_place_10": tie_at_tenth(g, m) if m in KM else None,
                             "largest_tie_in_top10": largest_tie(g, m) if m in KM else None})
summary = pl.DataFrame(summary_rows)
print({g: round(v, 3) for g, v in chance.items()}, "= chance, toxins in 10")
summary
""")

code(r"""
fig, axs = pf.figure(pf.TWO_COLUMN_MM, 74, ncols=4, sharey=True, sharex=True)
y = method_rows(METHODS)
for ax, g in zip(axs, GROUPS):
    s = summary.filter(pl.col("queries") == g)
    ax.axvline(chance[g], color=COLOUR["chance"], lw=1, label="chance (10 random reference entries)")
    for yi, m in zip(y, METHODS):
        r = s.filter(pl.col("method") == m).row(0, named=True)
        ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
        ax.plot([r["ci95_low"], r["ci95_high"]], [yi, yi], color=method_colour(m), lw=1)
        ax.plot(r["mean_toxins_in_top10"], yi, "o", color=method_colour(m), ms=3)
        ax.annotate(f"{r['mean_toxins_in_top10']:.2f}", (r["ci95_high"], yi), xytext=(2, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=5)
    n = s["n_queries"][0]
    ax.set_title(f"{g} ({n:,} queries)" if g == ALL else f"{g} queries ({n:,})", fontsize=6)
    ax.set_xlabel(f"Toxins in top {TOP_N} hits per query\n(mean, 95% CI over queries)")
# One x axis across the four panels: the claim is that the phyla disagree, so the panels
# have to be comparable by eye.
axs[0].set_xlim(0, float(summary["ci95_high"].max()) * 1.12)
axs[0].set_yticks(y, [LABEL[m] for m in METHODS])
pf.shared_legend(fig, frameon=False)
pf.save(fig, FIG / "365_toxins_in_top10_by_tool_and_phylum_cys2_phylum_run_swissprot", formats=("pdf", "png"))
summary.select("queries", "method", "mean_toxins_in_top10", "ci95_low", "ci95_high", "times_chance")
""")

md(r"""
**How to read it.** Each row is one tool; the dot is the mean over that panel's queries and
the line its 95% interval. A dot further right puts more toxins in a query's top 10. The
question of this notebook is whether any red row (kmerseek `cys2`) sits to the right of
the blue row (the regex that allows each gap to differ by 2), clear of its interval. The
pink row is the best `cys_hp3` setting of notebook 297. It does on Arthropoda queries and
does not on Mollusca queries.
""")

md(r"""
## 3. kmerseek `cys2` against the slack-2 regex and phmmer, query by query

Both tools score the same queries, so the direct test is the per-query difference:
kmerseek's toxins in its top 10 minus the other tool's, for each query, then the mean of
those differences with a 95% bootstrap interval (queries resampled, 10,000 draws). Above 0
means kmerseek puts more toxins in the top 10. The table also counts the queries where
kmerseek is ahead, level and behind.
""")

code(r"""
COMPARE = ["regex slack 2", f"phmmer E<={PHMMER_MAX_EVALUE}"]
diff_rows = []
for g in GROUPS:
    for name in CYS2:
        km = group_values(g, name)
        for other in COMPARE:
            d = km - group_values(g, other)
            mean, lo, hi = cfu.bootstrap_mean_ci(d)
            diff_rows.append({"queries": g, "kmerseek": name, "against": other,
                              "mean_difference": round(mean, 3), "ci95_low": round(lo, 3),
                              "ci95_high": round(hi, 3), "n_kmerseek_ahead": int((d > 0).sum()),
                              "n_level": int((d == 0).sum()), "n_kmerseek_behind": int((d < 0).sum())})
diffs = pl.DataFrame(diff_rows)

fig, axs = pf.figure(pf.TWO_COLUMN_MM, 60, ncols=4, sharey=True)
y = -np.arange(len(CYS2), dtype=float)
offset = {"regex slack 2": 0.13, f"phmmer E<={PHMMER_MAX_EVALUE}": -0.13}
for ax, g in zip(axs, GROUPS):
    ax.axvline(0, color=COLOUR["chance"], lw=1, label="no difference")
    for other in COMPARE:
        s = diffs.filter((pl.col("queries") == g) & (pl.col("against") == other))
        yy = y + offset[other]
        m = s["mean_difference"].to_numpy()
        ax.errorbar(m, yy, xerr=[m - s["ci95_low"].to_numpy(), s["ci95_high"].to_numpy() - m],
                    fmt="o", ms=3, capsize=0, color=method_colour(other), lw=1,
                    label=f"kmerseek minus {LABEL[other]}")
    for yi in y:
        ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
    ax.set_title(g if g == ALL else f"{g} queries", fontsize=6)
axs[0].set_yticks(y, [f"cys2 k{k}" for k in KSIZES])
axs[0].set_ylabel("kmerseek setting")
fig.supxlabel(f"kmerseek's toxins in its top {TOP_N} minus the other tool's, per query "
              "(mean over queries, 95% CI); above 0: kmerseek puts more toxins in the top 10", fontsize=7)
pf.shared_legend(fig, frameon=False)
pf.save(fig, FIG / "365_per_query_difference_cys2_vs_regex_slack2_and_phmmer_phylum_run_swissprot",
        formats=("pdf", "png"))
diffs
""")

code(r"""
# The decision rule from the first cell, applied.
regex_mean = {g: summary.filter((pl.col("queries") == g) & (pl.col("method") == "regex slack 2"))
              ["mean_toxins_in_top10"][0] for g in GROUPS}
verdict_rows = []
for name in CYS2:
    pooled = diffs.filter((pl.col("queries") == ALL) & (pl.col("kmerseek") == name)
                          & (pl.col("against") == "regex slack 2")).row(0, named=True)
    km_mean = {g: summary.filter((pl.col("queries") == g) & (pl.col("method") == name))
               ["mean_toxins_in_top10"][0] for g in GROUPS}
    n_phyla_ahead = sum(km_mean[c] > regex_mean[c] for c in CLADES)
    beats = pooled["ci95_low"] > 0 and n_phyla_ahead >= 2
    below = pooled["ci95_high"] < 0
    verdict_rows.append({"setting": name, "pooled_difference": pooled["mean_difference"],
                         "ci95": f"{pooled['ci95_low']:.3f} to {pooled['ci95_high']:.3f}",
                         "n_phyla_kmerseek_mean_above_regex": n_phyla_ahead,
                         "verdict": "beats the slack-2 regex" if beats
                         else "below the slack-2 regex" if below else "undecided"})
verdict = pl.DataFrame(verdict_rows)
display(verdict)

# The same comparison per phylum. NOT part of the rule above, which is pooled: this is
# read after the fact, and is reported as such.
per_phylum_rows = []
for name in CYS2:
    for c in CLADES:
        d = diffs.filter((pl.col("queries") == c) & (pl.col("kmerseek") == name)
                         & (pl.col("against") == "regex slack 2")).row(0, named=True)
        per_phylum_rows.append({"setting": name, "phylum": c,
                                "kmerseek_mean": summary.filter((pl.col("queries") == c) & (pl.col("method") == name))["mean_toxins_in_top10"][0],
                                "regex_slack2_mean": regex_mean[c],
                                "difference": d["mean_difference"],
                                "ci95": f"{d['ci95_low']:.3f} to {d['ci95_high']:.3f}",
                                "interval_above_0": d["ci95_low"] > 0})
per_phylum = pl.DataFrame(per_phylum_rows)
per_phylum
""")

md(r"""
## 3b. Is the Mollusca result an effect of short peptides?

A query shorter than k has no k-mers, so kmerseek returns nothing for it and it counts as
0 toxins, while the regex still scores it. Half of the Mollusca queries are shorter than
28 residues. This section repeats the comparison on the queries at least k residues long,
to see whether that alone puts `cys2` behind on Mollusca. It was written after the per-
phylum numbers above were read, so it is a check on them, not part of the decision rule.
""")

code(r"""
short_rows = []
for name, (a, k) in zip(KM, SETTINGS):
    if a != "cys2":
        continue
    for c in CLADES:
        q = clade[c]["queries"]
        long_ids = set(q.filter(pl.col("peptide_length") >= k)["query_id"])
        km = np.array([per_query[c][name][x] for x in clade[c]["qids"] if x in long_ids])
        rx = np.array([per_query[c]["regex slack 2"][x] for x in clade[c]["qids"] if x in long_ids])
        mean, lo, hi = cfu.bootstrap_mean_ci(km - rx)
        short_rows.append({"setting": name, "phylum": c, "n_queries_at_least_k": len(km),
                           "n_queries": q.height, "kmerseek_mean": round(float(km.mean()), 3),
                           "regex_slack2_mean": round(float(rx.mean()), 3),
                           "difference": round(mean, 3), "ci95": f"{lo:.3f} to {hi:.3f}",
                           "interval_above_0": lo > 0})
short_check = pl.DataFrame(short_rows)

fig, axs = pf.figure(pf.TWO_COLUMN_MM, 52, ncols=3, sharey=True, sharex=True)
y = -np.arange(len(KSIZES), dtype=float)
for ax, c in zip(axs, CLADES):
    ax.axvline(0, color=COLOUR["chance"], lw=1, label="no difference")
    allq = diffs.filter((pl.col("queries") == c) & (pl.col("against") == "regex slack 2")).sort("kmerseek")
    sub = short_check.filter(pl.col("phylum") == c).sort("setting")
    for yi in y:
        ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
    ax.plot(allq["mean_difference"], y + 0.13, "o", color=COLOUR["cys2"], ms=3,
            label="every query of the phylum")
    ax.plot(sub["difference"], y - 0.13, "o", mfc="white", color=COLOUR["cys2"], ms=3,
            label="only queries at least k residues long")
    for yi, r in zip(y, sub.iter_rows(named=True)):
        ax.annotate(f"{r['n_queries_at_least_k']:,}/{r['n_queries']:,}", (1.0, yi - 0.13),
                    xycoords=("axes fraction", "data"), ha="right", va="center", fontsize=5)
    ax.set_title(f"{c} queries", fontsize=6)
axs[0].set_yticks(y, [f"cys2 k{k}" for k in KSIZES])
fig.supxlabel(f"kmerseek's toxins in its top {TOP_N} minus the slack-2 regex's, per query (mean); "
              "above 0: kmerseek puts more toxins in the top 10", fontsize=7)
pf.shared_legend(fig, frameon=False)
pf.save(fig, FIG / "365_short_query_check_cys2_vs_regex_slack2_phylum_run_swissprot", formats=("pdf", "png"))
short_check
""")

md(r"""
## 3c. Do cone snails lose because they are cone snails, or because of where their queries came from?

The three phyla are not the same kind of query set. Every Arthropoda and Cnidaria query is
a Swiss-Prot entry, but the Mollusca queries are 2,633 ConoServer entries and 1,022
Swiss-Prot ones. So the phylum split in section 3 also separates two query sources, and
sections 2 and 3 cannot tell the two apart. This section splits the Mollusca queries by
their `source` column and scores each part on its own, against the same held-out
reference. Like 3b it was written after the per-phylum numbers were read.

If `cys2` is behind the regex on both parts, the loss is about cone snails. If it is behind
only on the ConoServer part, the loss is about where those queries came from, and the
Arthropoda-against-Mollusca contrast of section 3 is partly a ConoServer-against-Swiss-Prot
contrast.
""")

code(r"""
MOLLUSCA_SOURCES = ["ConoServer", "Swiss-Prot"]
mq = clade["Mollusca"]["queries"]
print({s: int((mq["source"] == s).sum()) for s in sorted(mq["source"].unique())}, "= Mollusca queries by source")
source_ids = {s: mq.filter(pl.col("source") == s)["query_id"].to_list() for s in MOLLUSCA_SOURCES}
assert sum(len(v) for v in source_ids.values()) == mq.height, "a Mollusca query has some other source"


def source_values(source: str, method: str) -> np.ndarray:
    return np.array([per_query["Mollusca"][method][q] for q in source_ids[source]])


source_rows = []
for s in MOLLUSCA_SOURCES:
    for m in METHODS:
        v = source_values(s, m)
        mean, lo, hi = cfu.bootstrap_mean_ci(v)
        row = {"source": s, "n_queries": len(v), "method": m,
               "mean_toxins_in_top10": round(mean, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3)}
        if m in CYS2:
            d = v - source_values(s, "regex slack 2")
            dm, dlo, dhi = cfu.bootstrap_mean_ci(d)
            row |= {"difference_vs_regex_slack2": round(dm, 3), "diff_ci95": f"{dlo:.3f} to {dhi:.3f}",
                    "interval_above_0": dlo > 0, "diff_low": dlo, "diff_high": dhi, "diff_mean": dm}
        source_rows.append(row)
by_source = pl.DataFrame(source_rows, infer_schema_length=None)
# Median peptide length of each part, since a query shorter than k gives kmerseek nothing.
print({s: float(mq.filter(pl.col("source") == s)["peptide_length"].median()) for s in MOLLUSCA_SOURCES},
      "= median peptide length (residues)")

fig, axs = pf.figure(pf.TWO_COLUMN_MM, 72, ncols=2)
FILL = {"ConoServer": None, "Swiss-Prot": "white"}
y = method_rows(METHODS)
ax = axs[0]
ax.axvline(chance["Mollusca"], color=COLOUR["chance"], lw=1, label="chance (10 random reference entries)")
for yi, m in zip(y, METHODS):
    ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
    for s, dy in zip(MOLLUSCA_SOURCES, (0.16, -0.16)):
        r = by_source.filter((pl.col("source") == s) & (pl.col("method") == m)).row(0, named=True)
        ax.plot([r["ci95_low"], r["ci95_high"]], [yi + dy] * 2, color=method_colour(m), lw=1)
        ax.plot(r["mean_toxins_in_top10"], yi + dy, "o", color=method_colour(m), ms=3, mfc=FILL[s],
                label=f"query from {s} ({len(source_ids[s]):,})" if m == METHODS[0] else None)
ax.set_yticks(y, [LABEL[m] for m in METHODS])
ax.set_xlim(0, None)
ax.set_xlabel(f"Toxins in top {TOP_N} hits per query\n(mean, 95% CI over queries)")
ax.set_title("a. Mollusca queries scored by source", fontsize=6, loc="left")

ax = axs[1]
yk = -np.arange(len(CYS2), dtype=float)
ax.axvline(0, color=COLOUR["chance"], lw=1, ls=(0, (3, 2)), label="no difference between the two (0)")
for yi, m in zip(yk, CYS2):
    ax.axhline(yi, color="#dddddd", lw=0.3, zorder=0)
    for s, dy in zip(MOLLUSCA_SOURCES, (0.16, -0.16)):
        r = by_source.filter((pl.col("source") == s) & (pl.col("method") == m)).row(0, named=True)
        ax.plot([r["diff_low"], r["diff_high"]], [yi + dy] * 2, color=COLOUR["cys2"], lw=1)
        ax.plot(r["diff_mean"], yi + dy, "o", color=COLOUR["cys2"], ms=3, mfc=FILL[s])
ax.set_yticks(yk, [f"cys2 k{k}" for k in KSIZES])
ax.set_xlabel(f"kmerseek minus the slack-2 regex, toxins in the top {TOP_N}\n"
              "per query (mean, 95% CI); below 0: kmerseek puts fewer")
ax.set_title("b. cys2 against the regex, within each source", fontsize=6, loc="left")
pf.shared_legend(fig, frameon=False)
pf.save(fig, FIG / "365_mollusca_by_query_source_conoserver_vs_swissprot_phylum_run_swissprot",
        formats=("pdf", "png"))
by_source.drop("diff_low", "diff_high", "diff_mean")
""")

md(r"""
## 4. Did the pilot's full-share estimate predict the full run for `cys2`?

Notebook 296, section 2b, estimated each tool's toxins in the top 10 at the full
reference's toxin share by dropping toxins at random from the pilot reference. Notebook
297 found that estimate 3 to 7 times too low for `cys_hp3`. The `cys2` numbers below are
copied from notebook 296's printed tables (PR 167) and set against the full run on the
same 59 Cnidaria queries. A ratio of 1 means the estimate was right; above 1, too low.
""")

code(r"""
# Notebook 296's printed tables: k -> (pilot mean at 27.5% toxins, estimate at 1.32% toxins).
PILOT_NB296_CYS2 = {12: (4.91, 1.75), 16: (5.03, 1.82), 20: (4.91, 1.53), 24: (4.01, 1.20), 28: (4.37, 0.98)}
pilot_table = PILOT / "references/query_table.tsv"
if pilot_table.exists():
    pilot_qids = set(pl.read_csv(pilot_table, separator="\t")["query_id"])
    assert len(pilot_qids) == 59 and pilot_qids <= set(clade["Cnidaria"]["qids"])
    cn = long.filter(pl.col("phylum") == "Cnidaria")
    pilot_rows = []
    for k in KSIZES:
        v = cn.filter((pl.col("method") == f"kmerseek cys2 k{k}")
                      & pl.col("query_id").is_in(list(pilot_qids)))["toxins_in_top10"].to_numpy()
        mean59, lo59, hi59 = cfu.bootstrap_mean_ci(v)
        pilot_rows.append({"k": k, "pilot_27pct_toxins": PILOT_NB296_CYS2[k][0],
                           "pilot_estimate_at_full_share": PILOT_NB296_CYS2[k][1],
                           "full_run_same_59_queries": round(mean59, 3), "ci95_low_59": round(lo59, 3),
                           "ci95_high_59": round(hi59, 3),
                           "full_59_over_estimate": round(mean59 / PILOT_NB296_CYS2[k][1], 2)})
    pilot_check = pl.DataFrame(pilot_rows)
    fig, ax = pf.figure(pf.ONE_COLUMN_MM, 55)
    ax.plot(pilot_check["k"], pilot_check["pilot_estimate_at_full_share"], "^-", color=COLOUR["cys2"], mfc="white",
            ms=3, lw=0.8, label="pilot estimate at 1.32% toxins (notebook 296, 2b)")
    ax.errorbar(pilot_check["k"], pilot_check["full_run_same_59_queries"],
                yerr=[pilot_check["full_run_same_59_queries"] - pilot_check["ci95_low_59"],
                      pilot_check["ci95_high_59"] - pilot_check["full_run_same_59_queries"]],
                fmt="o-", color=COLOUR["cys2"], ms=3, lw=0.8, label="full run, the same 59 Cnidaria queries (95% CI)")
    ax.set_xticks(KSIZES)
    ax.set_xlabel("cys2 k-mer size (residues)")
    ax.set_ylabel(f"Toxins in top {TOP_N} per query (mean)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    pf.save(fig, FIG / "365_pilot_estimate_vs_full_run_cys2_cnidaria_phylum_run_swissprot", formats=("pdf", "png"))
    display(pilot_check)
else:
    print(f"no pilot query table at {pilot_table}; section skipped")
""")

md(r"""
## 5. One query's top 10, with names and residues

The query below is the one where the best `cys2` setting (highest mean over all queries in
section 2) puts the most toxins in its top 10 beyond what the slack-2 regex does. Ties go
to the longer peptide. The reduce step was allowed to leave out the pairs of any tied group
over 10,000 targets, but no group in this run came close (the largest, in section 2's
table, is well under it), so every query's top-10 pairs are here.

Every target in the score groups that reach this query's top 10 is listed, including the
targets of a group that runs past place 10, so the text below can speak for every row.
Each row gives the target's Swiss-Prot name, its source organism (the `OS=` field of the
Swiss-Prot header), how many residues of the matched region it shares with the query, and
the residues of the best matching region, query above target, with the region's
two-letter reading (`c` cysteine, `x` any other residue) under the query. Targets that
share a place are tied on score and on shared k-mer count, so their order in the list
carries no meaning. kmerseek regions here are ungapped.
""")

code(r"""
best_name = (summary.filter((pl.col("queries") == ALL) & pl.col("method").is_in(CYS2))
             .sort("mean_toxins_in_top10", descending=True)["method"][0])
best_k = int(best_name.rsplit("k", 1)[1])
wide = (long.filter(pl.col("method").is_in([best_name, "regex slack 2", f"phmmer E<={PHMMER_MAX_EVALUE}"]))
        .pivot(on="method", index=["phylum", "query_id"], values="toxins_in_top10")
        .with_columns(kmerseek_minus_regex=pl.col(best_name) - pl.col("regex slack 2")))
all_queries = pl.concat([clade[c]["queries"] for c in CLADES], how="diagonal_relaxed")
wide = wide.join(all_queries.select("query_id", "peptide", "peptide_length", "framework", "organism"), on="query_id")
pairs = pl.concat([pl.read_parquet(reduced(c, "cys2", best_k, "top10")).with_columns(phylum=pl.lit(c)) for c in CLADES])
# Queries whose top 10 is fully in the pairs table: the pairs ranked there reach place 10.
whole = (pairs.group_by("query_id").agg(n=pl.len())
         .join(pl.concat([TOOLS[c][best_name][1] for c in CLADES]).group_by("query_id").agg(pl.col("n").sum().alias("n_groups")),
               on="query_id").filter(pl.col("n") == pl.col("n_groups"))["query_id"])
example = (wide.filter(pl.col("query_id").is_in(whole.to_list()))
           .sort(["kmerseek_minus_regex", "peptide_length"], descending=True).row(0, named=True))
qid, c = example["query_id"], example["phylum"]
print(f"best cys2 setting by mean over all queries: {best_name}")
print(f"queries whose top-10 pairs were all copied: {whole.len():,} of {wide.height:,}")
print(f"query {qid}, {example['organism']} ({c}), framework {example['framework']}, {example['peptide_length']} aa")
print(f"  {example['peptide']}")
print(f"  slack-2 regex: {cfu.framework_regex(example['peptide'], slack=2)}")
print(f"  toxins in top {TOP_N}: {best_name} {example[best_name]:.2f}, regex slack 2 {example['regex slack 2']:.2f}, "
      f"phmmer {example[f'phmmer E<={PHMMER_MAX_EVALUE}']:.2f}; chance {chance[c]:.3f}")

# Every target in the score groups that reach this query's top 10, not only the first
# TOP_N of them: a tied group is listed whole, so the text can speak for every row shown.
# `place_group_starts` is the place the group begins at; within a group the order by
# accession carries no meaning, since every target in it has the same score.
example_key, example_descending = rank_key_of(pairs)
top = (pairs.filter(pl.col("query_id") == qid)
       .sort([*example_key, "target_accession"], descending=[*example_descending, False])
       .with_columns(place_group_starts=pl.col("n_before") + 1)
       .with_columns(toxin=pl.col("target_accession").is_in(list(clade[c]["toxins"]))))
want = set(top["target_accession"])
names, organisms = {}, {}
with gzip.open(SWISSPROT, "rt") as handle:
    for line in handle:
        if line.startswith(">") and line.split("|")[1] in want:
            accession = line.split("|")[1]
            names[accession] = line[1:].split(" ", 1)[1].split(" OS=")[0]
            # UniProt headers carry the source organism as `OS=<name> OX=<taxon id>`.
            organisms[accession] = line.split(" OS=", 1)[1].split(" OX=")[0] if " OS=" in line else ""
top = top.with_columns(name=pl.col("target_accession").replace_strict(names, default=""),
                       organism=pl.col("target_accession").replace_strict(organisms, default=""))
print(f"\ntargets listed: {top.height} (every target in the score groups reaching place {TOP_N})")
print(f"source organisms of those targets: {dict(sorted(top['organism'].value_counts().iter_rows()))}")
# A matched region lines the two stretches up residue for residue with no gaps, so the
# two strings are the same length on every row. That is asserted rather than assumed:
# `zip` would silently stop at the shorter one, and a denominator taken from the first
# row alone would be wrong for a query whose targets have regions of different lengths.
shared = top.with_columns(
    region_length=pl.col("best_region_subseq").str.len_chars(),
    target_region_length=pl.col("best_target_subseq").str.len_chars())
mismatched = shared.filter(pl.col("region_length") != pl.col("target_region_length"))
assert mismatched.is_empty(), (
    "a matched region and its target stretch differ in length, so the identical-residue "
    f"count below would be read over part of the pair only:\n{mismatched}")
shared = shared.with_columns(
    n_identical_residues_in_region=pl.struct("best_region_subseq", "best_target_subseq").map_elements(
        lambda r: sum(a == b for a, b in zip(r["best_region_subseq"], r["best_target_subseq"])),
        return_dtype=pl.Int64))
lengths = sorted(set(shared["region_length"]))
over = f"of {lengths[0]}" if len(lengths) == 1 else f"of {lengths[0]} to {lengths[-1]} residues each"
print(f"identical residues between the query's region and each target's, over {shared.height} targets: "
      f"{shared['n_identical_residues_in_region'].min()} to {shared['n_identical_residues_in_region'].max()} "
      f"{over}")
print("\nscore groups in this query's top 10 (targets tied on score and shared k-mers):")
print(TOOLS[c][best_name][1].filter(pl.col("query_id") == qid))

peptide = example["peptide"]
assert all(peptide.find(q) >= 0 for q in top["best_region_subseq"])
first = top.row(0, named=True)
# At most MAX_TARGET_ROWS target rows are drawn, with a line saying how many are left.
# A score group reaching place 10 can hold hundreds of targets (`largest_tie_in_top10` in
# section 2 reaches 1,302 at this very setting), and the figure's height grows with the
# rows, so an uncapped list would ask matplotlib for a drawing metres tall.
MAX_TARGET_ROWS = 16
shown = top.head(MAX_TARGET_ROWS)
left_out = top.height - shown.height
rows_drawn = [(f"query {qid.split(':')[1]} (whole peptide)", peptide, None, 0),
              # Every target in this group shares one `best_moltype_seq`, so the reading
              # is the group's, not one target's; naming it after the first row would
              # give that row a standing the equal scores do not support.
              ("two-letter reading of the shared region", first["best_moltype_seq"], None,
               peptide.find(first["best_region_subseq"]))] + [
    (f"place {r['place_group_starts']}: {r['target_accession']} {r['name'][:34]}", r["best_target_subseq"], r["toxin"],
     peptide.find(r["best_region_subseq"]))
    for r in shown.iter_rows(named=True)]
if left_out:
    print(f"figure: {shown.height} of {top.height} targets drawn, {left_out} more tied and not drawn")
fig, ax = pf.figure(pf.TWO_COLUMN_MM, 10 + 4.5 * len(rows_drawn))
width = max(len(r[1]) + r[3] for r in rows_drawn)
for i, (label, seq, toxin, start) in enumerate(rows_drawn):
    yi = -i
    for j, aa in enumerate(seq, start=start):
        if aa in "Cc":
            ax.add_patch(plt.Rectangle((j - 0.45, yi - 0.4), 0.9, 0.8, color=pf.OKABE_ITO["yellow"], lw=0))
        ax.text(j, yi, aa, ha="center", va="center", family="monospace", fontsize=6)
    ax.text(-1.2, yi, label, ha="right", va="center", fontsize=6)
    if toxin is not None:
        ax.plot(width + 0.8, yi, "s" if toxin else "x", color="black", ms=3)
ax.set_xlim(-30, width + 2)
ax.set_ylim(-len(rows_drawn) + 0.4, 3.4)
ax.axis("off")
# Three short lines, not one long one: a single line of caption is wider than the
# residues and makes constrained_layout shrink the drawing to nothing.
ax.text(-30, 2.4, "Yellow box: cysteine.  Square at the right: target carries UniProt's Toxin keyword; x: it does not.\n"
        f"{best_name}, best region of each target, under the query residues it matched.\n"
        "Targets sharing a place are tied on score, so their order here carries no meaning."
        + (f"\n{shown.height} of {top.height} targets drawn; {left_out} more are tied with them."
           if left_out else ""), fontsize=6, va="center")
pf.save(fig, FIG / f"365_example_{qid.split(':')[1]}_top10_regions_cys2_k{best_k}_phylum_run_swissprot",
        formats=("pdf", "png"))
shared.select("place_group_starts", "target_accession", "toxin", "name", "organism",
              "n_identical_residues_in_region", "region_length", *example_key,
              "n_tied", "best_region_subseq", "best_target_subseq", "best_moltype_seq")
""")

md(r"""
## Summary and conclusions

**Verdict under the rule: `cys2` is below the cysteine regex.** On all 5,121 queries
pooled, every `cys2` setting puts fewer toxins in a query's top 10 than a regular
expression built from the query's own cysteine spacing with each gap allowed to differ by
2 residues, and every interval of the per-query difference lies below 0. The rule asked
for an interval above 0; none is. By the rule written before the run was scored, the
k-mers add nothing the cysteine spacing does not.

**The pooled number hides a split between the phyla, and the split is the result worth
carrying forward.** On Arthropoda queries (spiders, scorpions) `cys2` beats the regex at
three of the four k, clear of the interval. On Mollusca queries (cone snails) it loses at
every k. Mollusca is 71% of the queries, so it decides the pooled number. This per-phylum
reading was made after the pooled rule was applied; it is a finding to test, not a passed
test. It is a choice among 12 comparisons against the regex (four k in three phyla), and
`cys2` k20 on Arthropoda is the largest of the 12 differences.

**Claims, each with its number.**

1. **Pooled over 5,121 queries from three phyla, each searched against Swiss-Prot without
   its own phylum (561,674 to 575,042 entries, 0.87 to 1.32% toxins), the slack-2 cysteine
   regex puts 1.72 toxins in a query's top 10 (95% CI 1.67 to 1.77) and the best `cys2`
   setting, k16, puts 1.60 (1.52 to 1.67).** Chance is 0.11; higher is better. The
   per-query difference is -0.120 (-0.190 to -0.049). The other k: 1.58 at k20, 1.37 at
   k24, 0.81 at k28.
2. **On the 1,231 Arthropoda queries, `cys2` k20 puts 2.37 toxins in the top 10 (2.20 to
   2.54) against 1.68 for the slack-2 regex and 1.28 for phmmer; the per-query difference
   against the regex is +0.689 (0.585 to 0.795), kmerseek ahead on 571 queries, level on
   158 and behind on 502.** k16 is +0.479 (0.349 to 0.613) and k24 +0.312 (0.206 to
   0.425), both intervals above 0; k28 is -0.407. This is the only phylum where any
   setting is clearly ahead of the regex at more than one k.
3. **On the 3,655 Mollusca queries, every `cys2` setting is behind the slack-2 regex:
   -0.291, -0.437, -0.582 and -1.163 at k 16, 20, 24 and 28, every interval below 0.**
   Short peptides do not explain it. Half of the Mollusca queries are shorter than 28
   residues and so give kmerseek no k-mers at all, but restricted to the queries at least
   k residues long the gap stays: -0.214 at k16 (3,086 queries), -0.293 at k20 (2,492),
   -0.480 at k24 (2,304) and -1.064 at k28 (1,832).
4. **`cys2` is far stronger than the other cysteine alphabet at every phylum: pooled 1.60
   against 0.97 for `cys_hp3` k11, and on Arthropoda 2.37 against 1.16.** Notebook 297
   concluded from `cys_hp3` alone that a cysteine alphabet adds nothing beyond the
   spacing; that conclusion does not carry to `cys2`, which pooled is level with phmmer
   (1.60 against 1.59, difference +0.012, interval -0.073 to 0.100) and on Arthropoda
   ahead of it by 1.09.
5. **For `cys2` the pilot's estimate at the full toxin share was within a factor of 2 at
   every k, but it still missed the full run's 95% interval at two of the four k.** On the
   same 59 Cnidaria queries the full run divided by the estimate is 0.53, 1.07, 1.21 and
   1.93 at k 16, 20, 24 and 28, so the estimate is off by at most about 2 times either
   way, where `cys_hp3` was off by 3 to 7 times (notebook 297). It lies inside the full
   run's interval at k20 (1.53 in 0.929 to 2.439) and k24 (1.20 in 0.727 to 2.278) and
   outside it at k16 (1.82 against 0.454 to 1.55, too high) and k28 (0.98 against 1.173 to
   2.698, too low). A factor of 2 either way is not close enough to pick a k from a pilot.
6. **One query, drawn residue by residue in section 5: the sea anemone peptide P0DPE5
   (framework C-C-C-C-CC, 46 residues), where `cys2` k16 returns 13 targets tied at the
   top and all 13 are toxins, while the slack-2 regex and phmmer put none in their top
   10.** All 13 are listed in section 5, with their organism: every one is a lycotoxin of
   the wolf spider *Lycosa singoriensis*. The shared region reads
   `xxxxxxcxxxxxxxcxxxxxxxxccxx` in the two-letter alphabet, the same cysteine spacing
   over 27 residues. All 13 tie on score (7.942293) and shared k-mers (22); B6DCY1,
   listed first only because tied targets are sorted by accession, shares 6 of those 27
   residues with the query; over all 13 targets the count runs 5 to 7. This is one query chosen as the
   largest single gap, not a typical one: on Cnidaria at k16 `cys2` is below the regex on
   average (0.46 against 1.06).

7. **The Mollusca loss is not an effect of where those queries came from.** Every
   Arthropoda and Cnidaria query is a Swiss-Prot entry, while the Mollusca queries are
   2,633 ConoServer entries and 1,022 Swiss-Prot ones, so the phylum contrast also
   separates two query sources. Scored apart (section 3c), `cys2` k16 is behind the
   slack-2 regex on both: -0.192 (-0.293 to -0.091) on the ConoServer queries and -0.547
   (-0.692 to -0.400) on the Swiss-Prot ones, and the gap widens with k on both. The
   Swiss-Prot part of Mollusca is the worse of the two, so the source cannot be what puts
   `cys2` behind on cone snails.

**What the numbers do not show.** On Mollusca a profile HMM reaches the regex's level as
well (phmmer 1.76 against 1.77), so what is at the ceiling on cone snails is not the
cysteine spacing in particular.

The regex's number and kmerseek's are not quite the same measurement. kmerseek returns a
nearly ranked list, where the group straddling place 10 holds 11 to 16 targets at the
median, while the slack-2 regex returns one undifferentiated pile averaging about 2,700
targets per Mollusca query, so its score is 10 times the toxin share of that whole pile.
The expected-value rule is applied to both in the same way, but the regex has no ranking
with which to answer the question, which makes it a floor for what the spacing alone can
do, not a retrieval tool anyone would run.

The truth is UniProt's Toxin keyword, which marks any
toxin, not a homolog with the same fold, so a toxin of an unrelated family counts as
correct. The intervals resample individual queries, and related peptides are not
independent, so they do not measure uncertainty across protein families; the Arthropoda
lead would need family-level resampling before it could be called general. `cys2` here has
no region extension, so a region is a gapless run of shared k-mers: a loop whose length
differs between the two peptides breaks the run in two, while the slack-2 regex is allowed
exactly that change (`tables/cys_frameworks/slack0_paired_difference.csv` measures what
the slack is worth). The key each setting is ranked on is the `ranking` column of section
1's table. The three k12 hit files (800 GB and 982 GB for Arthropoda and Mollusca, 254 GB
for Cnidaria) were not reduced, so k12 is not scored.

**Decisions.**

- Under the pre-registered rule, `cys2` does not beat the cysteine spacing pooled, and the
  claim "a cysteine alphabet retrieves venom peptides better than their spacing does"
  is not supported as stated.
- The Arthropoda result is the one thing worth another experiment: `cys2` k20 at +0.69
  toxins in the top 10 over the regex, on 1,231 queries. Before it can be claimed it needs
  resampling by protein family rather than by query, because the lead may rest on a few
  large families.
- Cone snails lose because they are cone snails, not because 72% of their queries are
  ConoServer entries: scored on their own, the 1,022 Swiss-Prot Mollusca queries put
  `cys2` further behind the regex than the ConoServer ones do. The query source is ruled
  out as the explanation, and the phylum reading stands.
- Cone snails behave as the published work predicts: the cysteine spacing alone is at the
  ceiling there, which is why Conus is a control with a known answer in any follow-up and
  not the place to look for a win.
- For the toxin-precursor kill test, this fixes the C-or-not-C setting at `cys2` k20 and
  says to expect a kill in Mollusca and the best chance in the arthropod lineages.
""")


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = (
    Path(__file__).resolve().parent.parent
    / "notebooks"
    / ("365_cys_frameworks_phylum_run_cys2_vs_phmmer_regex_swissprot.ipynb")
)
out.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {out}")
