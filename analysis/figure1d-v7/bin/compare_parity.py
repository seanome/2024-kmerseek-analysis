#!/usr/bin/env python3
"""Compare RC1 and release region rows of the same search, field by field.

    compare_parity.py --rc1 rc1.csv --release release.csv --setting NAME --out parity.json

Rows are matched by (query, target, region and target coordinates, chain count). Every column
the two outputs share is compared: strings and integers exactly, floats exactly and also with a
relative tolerance of 1e-12 (float noise). RC1's three Poisson columns, which the release
removed, are ignored.
"""

import argparse
import json

import polars as pl

KEY = ["query_name", "target_name", "region_start", "region_end", "target_start", "target_end",
       "region_n_chained"]
RC1_ONLY = {"query_poisson_pvalue", "region_poisson_score", "region_tail_probability"}
REL_TOL = 1e-12


def read(path):
    return pl.read_csv(path, infer_schema_length=0, null_values=[""])  # all strings


def numeric(s: pl.Series) -> pl.Series:
    return s.cast(pl.Float64, strict=False)


def compare(rc1: pl.DataFrame, rel: pl.DataFrame) -> dict:
    shared = [c for c in rel.columns if c in rc1.columns]
    out = {
        "rows_rc1": rc1.height, "rows_release": rel.height,
        "columns_rc1": rc1.width, "columns_release": rel.width,
        "rc1_only_columns": sorted(set(rc1.columns) - set(rel.columns)),
        "release_only_columns": sorted(set(rel.columns) - set(rc1.columns)),
        "duplicate_keys_rc1": rc1.height - rc1.select(KEY).unique().height,
        "duplicate_keys_release": rel.height - rel.select(KEY).unique().height,
    }
    j = rc1.select(shared).join(rel.select(shared), on=KEY, how="full", suffix="_rel", coalesce=True)
    only_rc1 = j.filter(pl.col("query_md5_rel").is_null()).height
    only_rel = j.filter(pl.col("query_md5").is_null()).height
    both = j.filter(pl.col("query_md5").is_not_null() & pl.col("query_md5_rel").is_not_null())
    out.update(rows_only_rc1=only_rc1, rows_only_release=only_rel, rows_matched=both.height)
    fields = {}
    for c in shared:
        if c in KEY:
            continue
        a, b = both[c], both[f"{c}_rel"]
        differ = (a != b).fill_null(False) | (a.is_null() != b.is_null())
        exact_diff = int(differ.sum())
        info = {"n_exact_diff": exact_diff}
        if exact_diff:
            fa, fb = numeric(a), numeric(b)
            if fa.null_count() == a.null_count() and fb.null_count() == b.null_count():
                denom = pl.max_horizontal(fa.abs(), fb.abs())
                # Equal values (inf == inf, NaN and NaN) differ by 0; two finite values by their
                # relative difference; any other change (a number to inf or NaN, +inf to -inf) by inf,
                # so it always counts as beyond float noise.
                same = (fa == fb).fill_null(False) | (fa.is_nan() & fb.is_nan()).fill_null(False)
                finite = (fa.is_finite() & fb.is_finite()).fill_null(False)
                # A null on either side is counted once, by the is_null term below.
                rel_d = pl.select(pl.when(same | fa.is_null() | fb.is_null()).then(0.0)
                                  .when(finite).then((fa - fb).abs() / denom)
                                  .otherwise(float("inf"))).to_series()
                info["max_rel_diff"] = float(rel_d.max() or 0.0)
                info["n_beyond_tol"] = int((rel_d > REL_TOL).sum()) + int((fa.is_null() != fb.is_null()).sum())
            else:
                info["n_beyond_tol"] = exact_diff
                info["non_numeric"] = True
            ex = both.filter(differ).select(KEY + [c, f"{c}_rel"]).head(3)
            info["examples"] = ex.rows()
        fields[c] = info
    out["fields"] = fields
    out["fields_differing_beyond_float_noise"] = sorted(
        c for c, v in fields.items() if v.get("n_beyond_tol", 0) > 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rc1", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"setting": a.setting, **compare(read(a.rc1), read(a.release))}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "fields"}, indent=1, default=str))


if __name__ == "__main__":
    main()
