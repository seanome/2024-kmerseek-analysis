"""Step 0.8: describe the 31 kmerseek 0.6.0 SCOPe40 pair tables.

One row per kmerseek setting: whether the two domain columns exist, the row count, and for
region_evalue (and for jaccard on the exact setting) the minimum, maximum and the counts of
null, NaN and infinite values. Reads only the needed columns with pl.scan_parquet.

Usage: python pair_table_ranges.py settings.txt <pairs dir> <out.tsv>
"""

import sys

import polars as pl

settings_file, pairs_dir, out_path = sys.argv[1:4]
settings = [s.strip() for s in open(settings_file) if s.strip()]
score_stats = ["min", "max", "n_null", "n_nan", "n_inf"]


def describe(lf, col):
    """Minimum, maximum and counts of null, NaN and infinite values of one float column."""
    c = pl.col(col)
    finite = c.filter(c.is_finite())
    return lf.select(
        finite.min().alias("min"),
        finite.max().alias("max"),
        c.is_null().sum().alias("n_null"),
        c.is_nan().sum().alias("n_nan"),
        c.is_infinite().sum().alias("n_inf"),
    ).collect().row(0, named=True)


rows = []
for s in settings:
    path = f"{pairs_dir}/{s}.pairs.parquet"
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    row = {
        "setting": s,
        "has_query_domain": "query_domain" in schema,
        "has_target_domain": "target_domain" in schema,
        "n_rows": lf.select(pl.len()).collect().item(),
    }
    for col in ["region_evalue", "jaccard"]:
        want = col == "region_evalue" or s.endswith(".exact")
        if want and col in schema:
            stats = describe(lf, col)
        else:
            stats = {k: None for k in score_stats}
        row[f"has_{col}"] = col in schema
        for k in score_stats:
            row[f"{col}_{k}"] = stats[k]
    rows.append(row)
    print(s, row, flush=True)

pl.DataFrame(rows).write_csv(out_path, separator="\t", null_value="")
