#!/usr/bin/env python3
"""Write a readable zero-hit kmerseek table for validation and domain scoring."""
import sys
import polars as pl
schema = {"query_name": pl.String, "target_name": pl.String,
    **{k: pl.Int64 for k in ("region_start", "region_end", "target_start", "target_end", "region_search_space", "db_n_targets")},
    **{k: pl.Float64 for k in ("region_enrichment", "region_tail_probability", "region_poisson_score")}}
pl.DataFrame(schema=schema).write_parquet(sys.argv[1], compression="zstd")
