"""SCOPe40: per query superfamily, the true pairs kmerseek 0.4.0 finds and the ones only it finds.

Inputs
  --collect, --structure  the same two folders as scripts/scope40_kmerseek_only_pairs.py
  --domains               scope_domains.tsv (columns domain_id, scop_id), the pipeline's domain table

Output
  tables/scope40_kmerseek_only_pairs_by_superfamily.tsv
"""
import argparse
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "nextflow-runs" / "scope40-hitlists" / "bin"))
from scope40_curves import domain_table  # noqa: E402

TABLE = REPO / "tables" / "scope40_kmerseek_only_pairs_by_superfamily.tsv"
ap = argparse.ArgumentParser()
ap.add_argument("--collect", type=Path, required=True)
ap.add_argument("--structure", type=Path, required=True)
ap.add_argument("--domains", type=Path, required=True)
a = ap.parse_args()
dom = domain_table(a.domains)
# true pairs possible (same fold, ordered, query != target) per query superfamily
base = dom.group_by("superfamily").agg(pl.col("foldn").sum().alias("pairs_possible"), pl.len().alias("domains"))
tot = base["pairs_possible"].sum()
LEVELS = ["family", "superfamily", "fold"]
def tp(p): return pl.read_parquet(p).filter(pl.col("label").is_in(LEVELS)).select("query", "target", "label").unique(["query", "target"])
tools = [a.structure / f"fixed.{t}.hits_to_first_fp.parquet" for t in ("foldseek", "foldseek_tm", "3di_sensitive", "3di_exact")] + [a.collect / "scored" / f"{t}.real.hits_to_first_fp.parquet" for t in ("tea_sensitive.default", "tea_exact.default", "mmseqs2_seqseq.s7.5")]
bt = pl.concat([tp(f) for f in tools]).select("query", "target").unique()
q2sf = dom.select(pl.col("domain_id").alias("query"), "superfamily")
def cnt(prefix, col):
    x = pl.concat([tp(f) for f in (a.collect / "kmerseek").glob(f"{prefix}.*.hits_to_first_fp.parquet")]).unique(["query", "target"])
    allk = x.join(q2sf, on="query").group_by("superfamily").agg(pl.len().alias(col + "_found"))
    o = x.join(bt, on=["query", "target"], how="anti").join(q2sf, on="query").group_by("superfamily").agg(pl.len().alias(col + "_only"))
    return allk.join(o, on="superfamily", how="full", coalesce=True)
t = base.join(cnt("kmerseek", "real"), on="superfamily", how="left").join(cnt("kmerseek_shuffled", "shuffled"), on="superfamily", how="left").fill_null(0)
tools_found = bt.join(q2sf, on="query").group_by("superfamily").agg(pl.len().alias("other_tools_found"))
t = t.join(tools_found, on="superfamily", how="left").fill_null(0)
t = t.with_columns((100 * pl.col("pairs_possible") / tot).round(1).alias("pct_of_possible"), (100 * pl.col("real_only") / pl.col("real_only").sum()).round(1).alias("pct_of_real_only"),
                   (100 * pl.col("shuffled_only") / pl.col("shuffled_only").sum()).round(1).alias("pct_of_shuffled_only"),
                   (100 * pl.col("other_tools_found") / pl.col("pairs_possible")).round(1).alias("pct_possible_found_by_other_tools"))
# superfamily breaks ties, so the rows come out in the same order on every run
t = t.sort(["real_only", "superfamily"], descending=[True, False])
t.write_csv(TABLE, separator="\t")
with pl.Config(tbl_rows=15, tbl_cols=20, tbl_width_chars=250): print(t.head(12)); print(t.select(pl.col("real_only").sum(), pl.col("shuffled_only").sum(), pl.col("pairs_possible").sum(), pl.col("other_tools_found").sum(), pl.col("real_found").sum()))
