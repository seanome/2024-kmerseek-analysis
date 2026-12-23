"""Paired per-query test of kmerseek cys2 against the exact-spacing cysteine regex.

Notebook 365 pairs cys2 only against the slack-2 regex (each cysteine gap allowed to
differ by 2 residues) and against phmmer. The exact-spacing regex is scored there as a
mean, never as a paired per-query difference. This script adds that pairing, with the
notebook's own scoring code copied verbatim, so the two arms are comparable.

The published slack-2 differences are recomputed first as a control. If they do not
reproduce, the slack-0 numbers from the same code are not to be trusted either.

Run from the notebooks/ directory of a 2024-kmerseek-analysis checkout:

    cd notebooks && python ../scripts/cys_slack0_paired_test.py

It writes tables/cys_frameworks/slack0_paired_difference.csv and prints the same rows.

Caveat that travels with every number here: kmerseek's side is ranked on
`region_poisson_score`, which saturates at the floating-point floor for 12 to 88 per cent
of top-10 rows (tables/cys_frameworks/poisson_score_saturation.csv). The regex side does
not depend on that key. So the regex-against-regex comparison stands on its own, and
every row naming a cys2 setting is provisional until the searches are run again on a
kmerseek that writes a finite region E-value.
"""

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, ".")
import cys_framework_utils as cfu

DATA = Path(
    os.environ.get("CYS_PHYLUM_DIR", Path.home() / "data/cys-frameworks/phylum")
)
CLADES = ["Arthropoda", "Cnidaria", "Mollusca"]
ALL = "all three phyla"
TOP_N = 10
KSIZES = [16, 20, 24, 28]
CYS2 = [f"kmerseek cys2 k{k}" for k in KSIZES]
SCORE_KEY = ["best_region_poisson_score", "n_shared_kmers"]
METHODS = CYS2 + ["regex slack 0", "regex slack 2"]


def reduced(c: str, alphabet: str, k: int, kind: str) -> Path:
    return DATA / f"phylum.{c}.{alphabet}.k{k}.{kind}.parquet"


clade = {}
for c in CLADES:
    truth = set((DATA / f"phylum.{c}.truth.txt").read_text().split())
    reference = set((DATA / f"phylum.{c}.reference_accessions.txt").read_text().split())
    queries = pl.read_csv(DATA / f"phylum.{c}.query_table.tsv", separator="\t")
    counts = pl.read_csv(
        DATA / f"references/counts.phylum.{c}.tsv", separator="\t"
    ).row(0, named=True)
    toxins = truth & reference
    assert (
        queries.height == counts["n_queries"]
        and len(reference) == counts["n_reference"]
    )
    assert len(toxins) == counts["n_toxins_left"]
    clade[c] = {
        "toxins": toxins,
        "reference": reference,
        "qids": queries["query_id"].to_list(),
        "share": len(toxins) / len(reference),
    }


def regex_hits(c: str, slack: int) -> pl.DataFrame:
    return (
        pl.read_parquet(DATA / f"phylum.{c}.regex.d{slack}.pairs.parquet")
        .filter(pl.col("target_accession").is_in(list(clade[c]["reference"])))
        .unique(["query_id", "target_accession"])
    )


def kmerseek_groups(c: str, alphabet: str, k: int) -> pl.DataFrame:
    g = pl.read_parquet(reduced(c, alphabet, k, "top10_groups")).rename(
        {"n_tied": "n", "n_toxins": "t", "n_before": "before"}
    )
    return g.select(
        "query_id", *SCORE_KEY, pl.col("n", "t", "before").cast(pl.Int64)
    ).sort("query_id", "before")


def expected_from_groups(groups: pl.DataFrame) -> pl.DataFrame:
    return (
        groups.with_columns(
            slots=pl.min_horizontal(pl.col("n"), pl.lit(TOP_N) - pl.col("before")).clip(
                0
            )
        )
        .with_columns(v=pl.col("slots") * pl.col("t") / pl.col("n"))
        .group_by("query_id")
        .agg(pl.col("v").sum())
    )


def groups_of(
    scored: pl.DataFrame, key: list[str], descending: list[bool]
) -> pl.DataFrame:
    return (
        scored.group_by(["query_id", *key])
        .agg(n=pl.len().cast(pl.Int64), t=pl.col("toxin").sum().cast(pl.Int64))
        .sort(["query_id", *key], descending=[False, *descending])
        .with_columns(before=(pl.col("n").cum_sum() - pl.col("n")).over("query_id"))
    )


TOOLS = {}
for c in CLADES:
    TOOLS[c] = {}
    for k in KSIZES:
        TOOLS[c][f"kmerseek cys2 k{k}"] = ("kmerseek", kmerseek_groups(c, "cys2", k))
    for slack in (0, 2):
        TOOLS[c][f"regex slack {slack}"] = ("regex", regex_hits(c, slack))


def toxins_in_top(c: str, name: str) -> dict[str, float]:
    tool, hits = TOOLS[c][name]
    if tool == "kmerseek":
        per = expected_from_groups(hits)
    else:
        hits = hits.with_columns(
            toxin=pl.col("target_accession").is_in(list(clade[c]["toxins"]))
        )
        per = expected_from_groups(
            groups_of(hits.with_columns(tie=pl.lit(0)), ["tie"], [False])
        )
    got = dict(zip(per["query_id"], per["v"].cast(pl.Float64)))
    return {q: got.get(q, 0.0) for q in clade[c]["qids"]}


per_query = {c: {m: toxins_in_top(c, m) for m in METHODS} for c in CLADES}
long = pl.DataFrame(
    [
        {"phylum": c, "query_id": q, "method": m, "toxins_in_top10": v}
        for c in CLADES
        for m in METHODS
        for q, v in per_query[c][m].items()
    ]
)
GROUPS = [*CLADES, ALL]


def group_values(group: str, method: str) -> np.ndarray:
    sub = long.filter(pl.col("method") == method)
    if group != ALL:
        sub = sub.filter(pl.col("phylum") == group)
    return sub.sort("phylum", "query_id")["toxins_in_top10"].to_numpy()


rows = []
for g in GROUPS:
    for name in CYS2:
        km = group_values(g, name)
        for other in ("regex slack 2", "regex slack 0"):
            d = km - group_values(g, other)
            mean, lo, hi = cfu.bootstrap_mean_ci(d)
            rows.append(
                {
                    "queries": g,
                    "kmerseek": name,
                    "against": other,
                    "mean_difference": round(mean, 3),
                    "ci95_low": round(lo, 3),
                    "ci95_high": round(hi, 3),
                    "verdict": (
                        "above 0" if lo > 0 else "below 0" if hi < 0 else "straddles 0"
                    ),
                    "n_ahead": int((d > 0).sum()),
                    "n_level": int((d == 0).sum()),
                    "n_behind": int((d < 0).sum()),
                }
            )
diffs = pl.DataFrame(rows)

pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(220)

print("=== CONTROL: against the slack-2 regex, must match the published numbers")
print(diffs.filter(pl.col("against") == "regex slack 2"))

published = {
    ("all three phyla", "kmerseek cys2 k16"): (-0.120, -0.190, -0.049),
    ("all three phyla", "kmerseek cys2 k20"): (-0.138, None, None),
    ("all three phyla", "kmerseek cys2 k24"): (-0.352, None, None),
    ("all three phyla", "kmerseek cys2 k28"): (-0.909, None, None),
    ("Arthropoda", "kmerseek cys2 k16"): (0.479, 0.349, 0.613),
    ("Arthropoda", "kmerseek cys2 k20"): (0.689, 0.585, 0.795),
    ("Arthropoda", "kmerseek cys2 k24"): (0.312, 0.206, 0.425),
    ("Arthropoda", "kmerseek cys2 k28"): (-0.407, None, None),
    ("Mollusca", "kmerseek cys2 k16"): (-0.291, None, None),
    ("Mollusca", "kmerseek cys2 k20"): (-0.437, None, None),
    ("Mollusca", "kmerseek cys2 k24"): (-0.582, None, None),
    ("Mollusca", "kmerseek cys2 k28"): (-1.163, None, None),
}
bad = 0
for (g, name), (m, lo, hi) in published.items():
    r = diffs.filter(
        (pl.col("queries") == g)
        & (pl.col("kmerseek") == name)
        & (pl.col("against") == "regex slack 2")
    ).row(0, named=True)
    for label, want, got in (
        ("mean", m, r["mean_difference"]),
        ("lo", lo, r["ci95_low"]),
        ("hi", hi, r["ci95_high"]),
    ):
        if want is not None and abs(want - got) > 0.001:
            print(f"  MISMATCH {g} {name} {label}: published {want}, recomputed {got}")
            bad += 1
print(f"  control: {len(published)} published means checked, {bad} mismatches")
print(
    "  Arthropoda k20 ahead/level/behind, published 571/158/502:",
    diffs.filter(
        (pl.col("queries") == "Arthropoda")
        & (pl.col("kmerseek") == "kmerseek cys2 k20")
        & (pl.col("against") == "regex slack 2")
    )
    .select("n_ahead", "n_level", "n_behind")
    .row(0),
)

print()
print("=== NEW: against the exact-spacing regex (slack 0)")
print(diffs.filter(pl.col("against") == "regex slack 0"))

print()
print("=== what the slack is worth to the regex, per query (slack 2 minus slack 0)")
slack_rows = []
for g in GROUPS:
    d = group_values(g, "regex slack 2") - group_values(g, "regex slack 0")
    mean, lo, hi = cfu.bootstrap_mean_ci(d)
    n_hits0 = int((group_values(g, "regex slack 0") > 0).sum())
    slack_rows.append(
        {
            "queries": g,
            "kmerseek": "none, regex against regex",
            "against": "slack 2 minus slack 0",
            "mean_difference": round(mean, 3),
            "ci95_low": round(lo, 3),
            "ci95_high": round(hi, 3),
            "verdict": "above 0" if lo > 0 else "below 0" if hi < 0 else "straddles 0",
            "n_ahead": n_hits0,
            "n_level": None,
            "n_behind": None,
            "note": "n_ahead is queries with a toxin in the exact regex's top 10",
        }
    )
    print(
        f"  {g:<16} +{mean:.3f} ({lo:.3f} to {hi:.3f})   "
        f"queries with a toxin in the exact regex's top 10: {n_hits0} of {len(d)}"
    )

out = Path("../tables/cys_frameworks/slack0_paired_difference.csv")
(
    pl.concat(
        [diffs.with_columns(note=pl.lit("")), pl.DataFrame(slack_rows)], how="diagonal"
    ).write_csv(out)
)
print(f"\nwrote {out}")
