"""Step 1.7 b-d: known-answer checks on the kmerseek 0.6.0 false-positives-per-query tables.

b. The seven tools went in unchanged, so their 0.1, 1 and 10 readings must match the 0.5.0
   table: 21 rows, equal list_ended, each sensitivity within 0.0001.
c. The v060 curves table holds 38 names: the seven tools and 31 starting with "kmerseek.".
d. Within each name, sorted by n_fp, no sensitivity column ever goes down.

Run from the repo root. Prints PASS or FAIL per check; exits 1 if any fails.
"""

import sys

import polars as pl

TOOLS = ["foldseek", "foldseek_tm", "3di_sensitive", "3di_exact", "tea_sensitive", "tea_exact", "mmseqs2"]
SENS = ["sensitivity_family", "sensitivity_superfamily", "sensitivity_fold"]
ok = True


def report(label, passed, detail=""):
    global ok
    ok &= passed
    print(f"{label}: {'PASS' if passed else 'FAIL'} {detail}")


old = pl.read_csv("tables/scope40_fp_per_query_at.tsv", separator="\t").filter(pl.col("name").is_in(TOOLS))
new = pl.read_csv("tables/scope40_fp_per_query_at_v060.tsv", separator="\t").filter(pl.col("name").is_in(TOOLS))
j = old.join(new, on=["name", "fp_per_query"], how="inner", suffix="_v060")
diff = max((j[c] - j[f"{c}_v060"]).abs().max() for c in SENS)
same_ended = (j["list_ended"] == j["list_ended_v060"]).all()
report("1.7b tools match 0.5.0", j.height == 21 and old.height == 21 and new.height == 21 and same_ended and diff <= 1e-4,
       f"(rows joined {j.height}, list_ended equal {same_ended}, largest sensitivity difference {diff})")

curves = pl.read_csv("tables/scope40_fp_per_query_curves_v060.tsv", separator="\t",
                     schema_overrides={"worst_score_in_list": pl.Float64})
names = curves["name"].unique().to_list()
n_kmerseek = sum(n.startswith("kmerseek.") for n in names)
report("1.7c 38 names", len(names) == 38 and n_kmerseek == 31 and set(TOOLS) <= set(names),
       f"({len(names)} names, {n_kmerseek} kmerseek, all 7 tools present {set(TOOLS) <= set(names)})")

bad = []
for (name,), d in curves.sort("n_fp").group_by("name", maintain_order=True):
    for c in SENS:
        s = d[c].drop_nulls()
        if not s.is_sorted():
            bad.append((name, c))
report("1.7d no sensitivity goes down", not bad, f"({len(bad)} name-column pairs break it: {bad[:5]})")
sys.exit(0 if ok else 1)
