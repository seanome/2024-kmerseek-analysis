"""Step 2.5: the default rule (a different-fold hit is false) against the superfamily rule (a
different-superfamily hit is false), for the 38 lists scored with kmerseek 0.6.0.

a. Writes tables/scope40_fp_per_query_v060_both_rules.tsv: for each name and each of 0.1, 1 and
   10 false positives per query, superfamily sensitivity under each rule, side by side, with
   list_ended for each.
b. Known-answer check on the 30 non-exact kmerseek settings: join the two E-value check tables
   on (name, reported_evalue). The superfamily rule's false hits include every one of the
   default rule's, so on every row its n_fp must be at least the default rule's.

Run from the repo root. Exits 1 if check b fails.
"""

import sys

import polars as pl

KEY = ["name", "fp_per_query"]
at_fold = pl.read_csv("tables/scope40_fp_per_query_at_v060.tsv", separator="\t")
at_sf = pl.read_csv("tables/scope40_fp_per_query_at_v060_sf_rule.tsv", separator="\t")
assert at_fold.height == at_sf.height == 38 * 3, (at_fold.height, at_sf.height)
both = (at_fold.select(*KEY, pl.col("sensitivity_superfamily").alias("superfamily_sensitivity_default_rule"),
                       pl.col("list_ended").alias("list_ended_default_rule"))
        .join(at_sf.select(*KEY, pl.col("sensitivity_superfamily").alias("superfamily_sensitivity_superfamily_rule"),
                           pl.col("list_ended").alias("list_ended_superfamily_rule")), on=KEY, how="full",
              coalesce=True, validate="1:1")
        .sort(["name", "fp_per_query"]))
assert both.height == 114 and both.null_count().sum_horizontal()[0] == 0, both.null_count()
both.write_csv("tables/scope40_fp_per_query_v060_both_rules.tsv", separator="\t", float_precision=4)
print(f"a. both-rules table: {both['name'].n_unique()} names x 3 = {both.height} rows")

ck_fold = pl.read_csv("tables/scope40_evalue_check_v060.tsv", separator="\t")
ck_sf = pl.read_csv("tables/scope40_evalue_check_v060_sf_rule.tsv", separator="\t")
j = ck_fold.join(ck_sf, on=["name", "reported_evalue"], how="full", coalesce=True, suffix="_sf",
                 validate="1:1")
assert j["n_fp"].null_count() == 0 and j["n_fp_sf"].null_count() == 0, "the two check tables do not line up"
names = j["name"].n_unique()
bad = j.filter(pl.col("n_fp_sf") < pl.col("n_fp"))
ok = names == 30 and bad.height == 0
print(f"b. {names} settings, {j.height} rows; rows where the superfamily rule has fewer false hits: "
      f"{bad.height} -> {'PASS' if ok else 'FAIL'}")
if bad.height:
    print(bad)
sys.exit(0 if ok else 1)
