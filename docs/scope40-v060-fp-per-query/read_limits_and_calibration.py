"""Steps 1.8 and 1.9: how far each kmerseek 0.6.0 curve can be read, and how its reported
E-value compares with the measured count of false hits per query.

Run from the repo root:
  python docs/scope40-v060-fp-per-query/read_limits_and_calibration.py --suffix v060
  python docs/scope40-v060-fp-per-query/read_limits_and_calibration.py --suffix v060_sf_rule

Reads   tables/scope40_fp_per_query_curves_<suffix>.tsv
        tables/scope40_fp_per_query_at_<suffix>.tsv
        tables/scope40_evalue_check_<suffix>.tsv
        docs/scope40-v060-fp-per-query/pair_table_ranges.tsv  (step 0.8)
        docs/scope40-v060-fp-per-query/settings.txt
Writes  tables/scope40_fp_per_query_<suffix>_read_limits.tsv
        tables/scope40_evalue_calibration_<suffix>.tsv

Read limits, one row per kmerseek setting: the largest region_evalue in its pair table, the
largest false positives per query its curve reaches, and list_ended at 0.1, 1 and 10 (from the
at table). A sensitivity read where list_ended is true is a lower bound. The exact setting
gets ranked_by_jaccard = true. The column is set from the setting's name, not measured. Such
a list could be cut by a score it is not ranked by, which would affect its whole curve, not
only its end. Step 0.8 found no such cut (see max_region_evalue_in_pair_table).

Calibration, rules fixed before the numbers were seen: for each non-exact setting and each
reported E-value of 0.01, 0.1, 1 and 10 (grid values matched within a relative difference of
1e-9), n_fp, measured_fp_per_query, ratio = measured / reported, and within_factor_10 (true
when 0.1 <= ratio <= 10). When n_fp is below 10, ratio is "too_few_to_read" and
within_factor_10 is empty. The exact setting gets one row that says "no E-value".
"""

import argparse
from pathlib import Path

import polars as pl

DOCS = Path("docs/scope40-v060-fp-per-query")
READ_AT = (0.1, 1.0, 10.0)
REPORTED = (0.01, 0.1, 1.0, 10.0)
MIN_FP = 10

ap = argparse.ArgumentParser()
ap.add_argument("--suffix", required=True, choices=["v060", "v060_sf_rule"])
a = ap.parse_args()
sfx = a.suffix

settings = [s.strip() for s in open(DOCS / "settings.txt") if s.strip()]
ranges = pl.read_csv(DOCS / "pair_table_ranges.tsv", separator="\t")
curves = pl.read_csv(f"tables/scope40_fp_per_query_curves_{sfx}.tsv", separator="\t",
                     schema_overrides={"worst_score_in_list": pl.Float64}, infer_schema_length=None)
at = pl.read_csv(f"tables/scope40_fp_per_query_at_{sfx}.tsv", separator="\t", infer_schema_length=None)
check = pl.read_csv(f"tables/scope40_evalue_check_{sfx}.tsv", separator="\t")

limits, calib = [], []
for s in settings:
    name = f"kmerseek.{s}"
    exact = s.endswith(".exact")
    r = ranges.filter(pl.col("setting") == s)
    assert r.height == 1, s
    c = curves.filter(pl.col("name") == name)
    assert c.height > 0, name
    row = {"name": name, "max_region_evalue_in_pair_table": r["region_evalue_max"][0],
           "max_fp_per_query_reached": c["fp_per_query"].max()}
    for x in READ_AT:
        hit = at.filter((pl.col("name") == name) & ((pl.col("fp_per_query") - x).abs() < 1e-9))
        assert hit.height == 1, (name, x)
        row[f"list_ended_at_{x:g}"] = hit["list_ended"][0]
    row["ranked_by_jaccard"] = exact
    limits.append(row)

    if exact:
        assert check.filter(pl.col("name") == name).height == 0, name
        calib.append({"name": name, "reported_evalue": None, "n_fp": None, "measured_fp_per_query": None,
                      "ratio": "no E-value", "within_factor_10": None})
        continue
    d = check.filter(pl.col("name") == name)
    for e in REPORTED:
        m = d.filter(((pl.col("reported_evalue") - e).abs() / e) <= 1e-9)
        assert m.height == 1, (name, e, m.height)
        n_fp, measured = m["n_fp"][0], m["measured_fp_per_query"][0]
        if n_fp < MIN_FP:
            ratio, within = "too_few_to_read", None
        else:
            q = measured / e
            ratio, within = f"{q:.4g}", 0.1 <= q <= 10
        calib.append({"name": name, "reported_evalue": e, "n_fp": n_fp, "measured_fp_per_query": measured,
                      "ratio": ratio, "within_factor_10": within})

pl.DataFrame(limits).write_csv(f"tables/scope40_fp_per_query_{sfx}_read_limits.tsv", separator="\t",
                               float_precision=6)
cal = pl.DataFrame(calib, schema_overrides={"reported_evalue": pl.Float64, "n_fp": pl.Int64,
                                             "measured_fp_per_query": pl.Float64, "ratio": pl.String,
                                             "within_factor_10": pl.Boolean})
cal.write_csv(f"tables/scope40_evalue_calibration_{sfx}.tsv", separator="\t", float_precision=6, null_value="")
print(f"read limits: {len(limits)} settings; calibration: {cal.height} rows")
with pl.Config(tbl_rows=-1, fmt_str_lengths=60, tbl_width_chars=200):
    print(pl.DataFrame(limits))
    print(cal.group_by("reported_evalue").agg(
        pl.len().alias("n"), pl.col("within_factor_10").sum().alias("within"),
        (pl.col("ratio") == "too_few_to_read").sum().alias("too_few")).sort("reported_evalue"))
