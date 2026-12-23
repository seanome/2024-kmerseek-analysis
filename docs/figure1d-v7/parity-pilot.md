# Parity pilot: kmerseek 0.6.0 RC1 against the release (2026-12-19)

Same index, same flags, and the same 200 seed-1 shuffled queries (`analysis/figure1d-v7/pilot_queries_200.txt`,
drawn from the 5,713 with seed 20261219). RC1 ran with `--max-query-pvalue 2`, so its Poisson OR-filter
passes every pair. The release ran with `--max-evalue inf`. Job script: `analysis/figure1d-v7/jobs/parity_pilot.sbatch`.
Comparator: `bin/compare_parity.py`. Results: `analysis/figure1d-v7/results/pilot/`.

| setting | region rows RC1 / release | rows on one side only | shared columns that differ | run_step rows, rebuilt step vs region_evalue |
|---|---|---|---|---|
| hp_lehninger2.k15.c2 | 958,347 / 958,347 | 0 | none (45 compared) | 586, max relative difference 2.5e-16 |
| protein20.k4.c_max | 491,313 / 491,313 | 0 | none (45 compared) | 0 (every region has a KA E-value) |

Rows were matched by query, target, both sets of coordinates and chain count. Every value was compared as
text first; a column counts as differing when a number changes by more than 1e-12 of its size, a value
appears or disappears, or a number changes to or from inf or NaN. "none" means no such change.
The committed `parity.json` files were written by an earlier version of `compare_parity.py`: its
`n_exact_diff` of 586 for `region_ka_evalue` in hp_lehninger2 counts rows that are empty on both sides
(the current code counts them as equal), and that version treated a number changing to inf or NaN as no
difference. 586 is also the number of hp_lehninger2 regions without a KA E-value (table above), and the
three examples it lists are empty on both sides, so the verdict most likely stands. That older code could
not tell those rows from a change to inf or NaN, though: to be certain, rerun `compare_parity.py` on the
pilot CSVs (`jobs/parity_pilot.sbatch`). RC1 also writes the three Poisson columns, which the release dropped.

Release image: `olgabot/kmerseek@sha256:9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6`.
Its label gives revision `7adb89a` and version 0.6.0. `search --help` lists `--max-evalue` and none of the
Poisson flags. The image has no python3, so the reducer runs on Sherlock's Python 3.12.1 with polars 1.34.0
(`$SCRATCH/venvs/nb275`), and kmerseek's output is piped into it.

Direct count: `bin/direct_count_check.py` reads the release CSV with the csv module only. It agrees with
the reducer on all 30 pair counts and all 30 region counts per setting (3 scores, matched and operational
regions, 5 cut-offs).

Cost per 200 queries, with 8 threads: hp_lehninger2 took 11.9 s and 1.6 GB peak (search alone) and 12.5 s
piped into the reducer. protein20 took 7.3 s and 1.2 GB (7.5 s piped into the reducer). The CSV would be 654 MB and 309 MB; the stream is
never written to disk in the full runs. Asks for the full runs (`tasks_primary.tsv`) come from the RC1
traces, which include the old scorer and so give an upper bound, scaled to 5,713 of 15,177 queries:
time × 2, memory × 1.2, with floors of 1 h and 16 GB.

Verdict: release scores equal RC1 scores on the same index, so the RC1-built indexes and their stored KA
fits are reused.
