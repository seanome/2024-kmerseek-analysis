"""Compare notebook 252's MMseqs2 outcomes before and after turning the prefilter off.

Before: `--exhaustive-search 1`, which in MMseqs2 18.8cc5c still runs the k-mer prefilter
for a sequence search. After: `--prefilter-mode 2`, every family protein aligned to every
database protein. Both were scored by the same scoreTransfer command
(nextflow-runs/deep-twilight-controls/rerun_mmseqs2_prefilter_mode2.sbatch).

    python scripts/compare_nb252_mmseqs2_prefilter.py <before outcomes.parquet> \
        <after outcomes.parquet> <before mmseqs2.tsv> <after mmseqs2.tsv> <outdir>

Writes to <outdir>:
  nb252_mmseqs2_prefilter_per_pair.tsv   one row per query, target and label: outcome,
                                         E-value and call before and after
  nb252_mmseqs2_prefilter_summary.tsv    the notebook's MMseqs2 numbers, before and after
"""

import sys
from pathlib import Path

import polars as pl

before_o, after_o, before_mm, after_mm, outdir = sys.argv[1:6]
outdir = Path(outdir)
outdir.mkdir(parents=True, exist_ok=True)

key = ["family", "query", "target", "label"]
cols = key + ["needle_identity_pct", "target_has_label", "outcome", "call_evalue"]


def mm(path):
    o = pl.read_parquet(path)
    return o, o.filter(pl.col("tool") == "mmseqs2").select(cols)


bo_all, bo = mm(before_o)
ao_all, ao = mm(after_o)

# Everything other than MMseqs2 must be identical between the two scorings. call_id is left
# out: calls are numbered across tools, so new MMseqs2 calls shift the other tools' numbers.
order = ["tool", "alphabet", "ksize", "query", "target", "label"]
other_b = bo_all.filter(pl.col("tool") != "mmseqs2").drop("call_id").sort(order, nulls_last=True)
other_a = ao_all.filter(pl.col("tool") != "mmseqs2").drop("call_id").sort(order, nulls_last=True)
print("other tools identical before and after (call_id aside):", other_b.equals(other_a))

per_pair = (
    bo.rename({"outcome": "outcome_before", "call_evalue": "evalue_before"})
    .join(
        ao.select(key + ["outcome", "call_evalue"]).rename(
            {"outcome": "outcome_after", "call_evalue": "evalue_after"}
        ),
        on=key,
        how="full",
        coalesce=True,
    )
    .with_columns(changed=pl.col("outcome_before") != pl.col("outcome_after"))
    .sort("family", "needle_identity_pct", "query", "target", "label")
)
per_pair.write_csv(outdir / "nb252_mmseqs2_prefilter_per_pair.tsv", separator="\t")

print("\noutcome before -> after, MMseqs2, every query-target-label row:")
print(
    per_pair.group_by("family", "outcome_before", "outcome_after")
    .len()
    .sort("family", "outcome_before", "outcome_after")
)
print("\nrows whose outcome changed:")
print(
    per_pair.filter(pl.col("changed")).select(
        "family", "needle_identity_pct", "query", "target", "label",
        "outcome_before", "outcome_after", "evalue_before", "evalue_after",
    )
)


def notebook_numbers(o, when):
    lab = o.filter(pl.col("target_has_label"))
    right = lab.filter(pl.col("outcome") == "correct")
    return (
        lab.group_by("family")
        .agg(pl.len().alias("n_label_pairs"))
        .join(
            right.group_by("family").agg(
                pl.col("needle_identity_pct").min().alias("lowest_identity_correct_pct"),
                pl.len().alias("n_correct"),
            ),
            on="family",
            how="left",
        )
        .join(
            o.group_by("family")
            .agg((pl.col("outcome") == "carried wrongly").sum().alias("n_carried_wrongly")),
            on="family",
        )
        .with_columns(when=pl.lit(when))
    )


summary = pl.concat([notebook_numbers(bo, "before"), notebook_numbers(ao, "after")]).sort(
    "family", "when", descending=[False, True]
)
summary.write_csv(outdir / "nb252_mmseqs2_prefilter_summary.tsv", separator="\t")
print("\nnotebook 252's MMseqs2 numbers (pairs that carry the label):")
print(summary)


# Raw alignments between family proteins, before normalising to outcomes
def aln(path):
    return pl.read_csv(path, separator="\t")


ab, aa = aln(before_mm), aln(after_mm)
print(f"\nfamily-to-family MMseqs2 alignments: before {ab.height}, after {aa.height}")
for name, d in (("before", ab), ("after", aa)):
    print(name, "rows with E <= 1000:", d.filter(pl.col("evalue") <= 1000).height
          if "evalue" in d.columns else d.columns)
