# Checks: SCOPe40 false positives per query, kmerseek 0.6.0

Run on Sherlock, 2026-12-21. Git commands used `ml system git/2.45.1`. The system git is 1.8.3.1 and has no `git worktree`.

## Part 0

**0.1 Fetch.** `git fetch --all --prune` failed in `$SCRATCH/2024-kmerseek-analysis`: "pack has 44 unresolved deltas", then "unable to read tree c443199...". That clone is missing objects. It was left untouched. Instead, a fresh clone of `git@github.com:seanome/2024-kmerseek-analysis.git` was made at `$SCRATCH/worktrees/scope40-fp-per-query-v060` (the path the prompt names for the worktree).

**Head commits at the start:**

| Branch | Head | Commit date |
|---|---|---|
| origin/main | a15cf894 | 2026-11-13 |
| origin/olgabot/scope40-false-positives-per-query (FPQ branch) | d09b7253 | 2026-12-08 |
| origin/codex/scope40-06-figures (figures branch) | a16ad224 | 2026-12-20 |

The figures branch has moved since the prompt was written (it said 0e27721).

**0.2 START.** `git show origin/main:nextflow-runs/scope40-hitlists/bin/scope40_curves.py | grep -c -- '--fp-per-query'` printed 0, so START is `origin/olgabot/scope40-false-positives-per-query` (d09b7253).

**0.3** Branch `olgabot/scope40-fp-per-query-v060` was made from START in the fresh clone. PASS.

**0.4** `settings.txt` has 31 lines, and exactly one ends in `.exact` (`massspec18.k4.exact`). PASS.

**0.5a** All 31 pair tables exist and are non-empty, 89 GB in total. PASS.

**0.5b** Both domain tables have 15,178 lines (15,177 data rows plus a header). `cmp` says they DIFFER at byte 18 of line 1:
- `results-scope40-hitlists/scope_domains.tsv` has the columns `domain_id scop_id`.
- `results-scope40-alphabet-ksize-v060/scope_domains.tsv` has the columns `domain_id scop_id scop_class scop_fold scop_superfamily scop_family`.

The first two columns are byte-identical in both files: the same 15,177 domains, in the same order, with the same SCOP IDs. On all 15,177 rows, the four extra columns are exactly what you get by cutting `scop_id` at each level. By the prompt's rule this is a STOP. It is waiting for Olga's decision.

**0.5c** The seven tools' `*.fp_per_query.tsv` files are all present. PASS.

**0.5d** The seven tools' hit lists (column 2 of lines 1 to 7 of `tasks_fp_per_query.tsv`) are all present. The task list has 92 lines. PASS.

**0.5e** `data/tea_scope40_rocx_files/foldseek.rocx` is a real file (267,936 bytes; first line `NAME SCOP FAM ...`), not a git-lfs pointer. PASS.

Olga decided in chat on 2026-12-21: treat 0.5b as PASS, because the domains are the same and only columns were added. Carrying on.

**0.9 Which kmerseek wrote the pair tables.** A pair table cannot prove its own version. Lines 1 and 6-7 of `docs/scope40-v060/README.md` on the figures branch (a16ad224) say:

> # SCOPe40 figures with kmerseek 0.6.0
> PR 238's completed run, image `olgabot/kmerseek:0.6.0-rc1-py`; the executable
> reports version 0.6.0. No sequence searches were rerun for this update.

The image tag says 0.6.0-rc1, and the README says the executable reports 0.6.0.

**0.6** `scope40_curves.py --help` lists `--fp-per-query`, `--evalue-grid`, `--only-new` and `--queries`. PASS.

**0.7** `make test PYTHON=$SCRATCH/venvs/nb275/bin/python` passed all three test files on the untouched checkout. PASS.

**0.8** Batch job 56609888: COMPLETED in 2 min 54 s, MaxRSS 11.3 GB. See `pair_table_ranges.tsv`. All 31 tables have `query_domain`, `target_domain` and `region_evalue`, and the exact table has `jaccard`. In every column there are 0 null, 0 NaN and 0 infinite values. The largest `region_evalue` per table runs from 40,428 (protein20.k5.c_max) to 21,756,515 (hp_thomas_dill_no_c2.k16.c2): none is near 10, so these lists were not cut at an E-value of 10. PASS.

## Part 1

**1.1** `curves/tasks_fp_per_query_v060.tsv` has 31 lines, and `awk -F'\t' '{print NF}' | sort | uniq -c` prints `31 6`. The exact setting is line 19 (`jaccard`, `--higher-first`). PASS.

**1.2** Added `fp-per-query-v060-sbatch` directly after `fp-per-query-sbatch`, and added its name to `.PHONY`. The existing target and `FP_EXTRA` are unchanged. `make -n` prints `sbatch --array=1-$n`, where `n` is the line count of `tasks_fp_per_query_v060.tsv` (31), and the output goes to `fp_per_query_v060/logs`. PASS.

**1.3 Pilot.** Array job 56610112, tasks 3 (`kmerseek.dayhoff6.k6.c_max`) and 19 (`kmerseek.massspec18.k4.exact`): both COMPLETED. Task 3 took 42 s with MaxRSS 21.1 GB. Task 19 took 28 s with MaxRSS 9.2 GB. Both `fp_per_query.tsv` files were written, and `evalue_check.tsv` only for dayhoff6. PASS.

**1.4** Array job 56610298 (1-31): 31 COMPLETED. The largest MaxRSS was 20.7 GB (task 3) and the longest time was 39 s. There are 31 `*.fp_per_query.tsv` and 30 `*.evalue_check.tsv` in `$SCRATCH/scope/results-scope40-hitlists/fp_per_query_v060/`. PASS.

**1.5** The seven tools' files were copied with `cp -n` from `fp_per_query/` into `fp_per_query_v060/`. Their sha256 sums match the originals:

| File | sha256 |
|---|---|
| foldseek.fp_per_query.tsv | 4e6972682349ca7b177abb74e26f9f3d9d5ddea70d8ec096b86d2961b0cfd726 |
| foldseek_tm.fp_per_query.tsv | 218514ff5ea82bb353c8a487f87e2d74540bdc69edd51db98f1b553d757ccdff |
| 3di_sensitive.fp_per_query.tsv | 4314c711ff6a313cb1ac0d96278e4bb929d8b1c8f83721d1d708ab7edd772b10 |
| 3di_exact.fp_per_query.tsv | 134c665ff966d71d0cb553cd98cda3e38756505a46096c04a14e0af5176049a8 |
| tea_sensitive.fp_per_query.tsv | d9290173d70caf1215667161694894b8d1a42ffc8bf144d20f24d48b5cd15fe7 |
| tea_exact.fp_per_query.tsv | 34583375b343c2817b481dd4e44a84251a644af43cb0a2455478a406c1a2ceaf |
| mmseqs2.fp_per_query.tsv | ae20935aa5f2d7e3f622071feeac314c716aaf44ae1bcdb338d9129c3215084d |

The folder holds 38 `*.fp_per_query.tsv` files, and `n_queries` is 5713 on every row of every one. PASS.

**1.6 Collector Python.** `$SCRATCH/venvs/nb275/bin/python -c "...; import matplotlib, numpy, polars, pubfig"` fails with `ModuleNotFoundError: No module named 'matplotlib'`. STOP, per the prompt: the 0.5.0 collector was run on Olga's laptop.

**1.6, after Olga's decision.** In chat on 2026-12-21, Olga chose to install on Sherlock. `matplotlib` 3.11.2 (with pillow 12.2.0) and `seaborn` were installed into `$SCRATCH/venvs/nb275` with `pip install --only-binary=:all:`. Without that flag, pip tried to build pillow from source and failed (Sherlock has glibc 2.17). numpy (2.2.6) and polars (1.34.0) are unchanged, and `pip check` finds no broken packages. Sherlock has no Arial and no Liberation Sans, so the Mac's Arial and Courier New `.ttf` files were copied to `~/.fonts` on Sherlock. The collector was run with `MPLCONFIGDIR=$SCRATCH/mplconfig-v060` so matplotlib built a new font cache, and `findfont("Arial", fallback_to_default=False)` finds `~/.fonts/Arial.ttf`. After this, the import check passes.

The collector got `--version {v050,v060}`, default `v050`. With v060: the table paths get `_v060`, `--merged` is refused, there is no merged or by-score-column figure, the legend says "kmerseek 0.6.0", and the E-value check figure has its first panel only (89 mm wide, no panel letter). Every other `v050` or `0.5.0` in the file is in the module docstring, in `VERSION_LABEL`, or in `draw_by_column` or `draw_merged`, which run only for v050. It was run with `--collect --version v060 --fp $SCRATCH/scope/results-scope40-hitlists/fp_per_query_v060` and exited 0.

**1.7** These checks come from `docs/scope40-v060-fp-per-query/check_part1.py`.
- a. `git status --short` lists two modified tracked files, `Makefile` and `scripts/scope40_fp_per_query.py`, and no 0.5.0 table, figure or task list. PASS.
- b. The tools' 0.1, 1 and 10 readings, v060 against 0.5.0: 21 rows joined, `list_ended` equal on all, and the largest sensitivity difference is 0.0. PASS.
- c. The v060 curves table has 38 names: 31 `kmerseek.` names plus the 7 tools. PASS.
- d. No sensitivity column goes down within any name. PASS.

**1.8** `tables/scope40_fp_per_query_v060_read_limits.tsv` is written. Every setting's curve reaches at least 30.5 false positives per query (protein20.k5.c_max is the shortest), so `list_ended` is false at 0.1, 1 and 10 for all 31. No reading in Part 1 is a lower bound. `massspec18.k4.exact` has `ranked_by_jaccard = true` (set from the setting's name). Note from 0.8: the largest `region_evalue` in its pair table is 246,305, so its list was not cut at an E-value of 10 either.

**1.9** `tables/scope40_evalue_calibration_v060.tsv`: 30 settings × 4 cut-offs, plus one `no E-value` row for the exact setting.

| Reported E-value | Within a factor of 10 | Too few to read (n_fp < 10) | Outside |
|---|---|---|---|
| 0.01 | 28 | 2 (aro_hyd_arg_chg_pol5.k8.c_min_x1.1: 8; gbmr4.k13.c_max: 0) | 0 |
| 0.1 | 29 | 1 (gbmr4.k13.c_max: 0) | 0 |
| 1 | 29 | 1 (gbmr4.k13.c_max: 0) | 0 |
| 10 | 29 | 0 | 1 (gbmr4.k13.c_max: ratio 0.0013) |

## Part 2

**2.1** `scope40_curves.py` got `--fp-rule {different-fold,different-superfamily}`, default `different-fold`. The new `is_false(rule)` marks a false hit: label 0 (different fold), or with the superfamily rule label 0 or 3 (same fold, another superfamily). `fp_per_query` sorts by a key that is 0 for a false hit and the label for a true one. Under the default rule this key equals the label, so the order is unchanged. With the superfamily rule, `sensitivity_fold` is written empty. Output file names are unchanged.

Byte-identity of the default rule on real data: array job 56611229 rescored foldseek, kmerseek.dayhoff6.k6.c_max and kmerseek.massspec18.k4.exact with the new scorer at the default rule. Its 4 output files are byte-identical (`cmp`) to those in `fp_per_query/` and `fp_per_query_v060/`. PASS.

**2.2** Three tests were added to `tests/test_scope40_curves.py`, with the domains D1 to D5 and the expected rows from the prompt. First, the default-rule half was run against the untouched scorer (`SF_TESTS_DEFAULT_ONLY=1`), and it passed, so those expectations are right. Then `make test PYTHON=$SCRATCH/venvs/nb275/bin/python` passed all tests, old and new. Mutation check: a copy of the scorer with the old label-only sort fails test 2 with first row `(0, 0.0, 0.1, 1.0, 0.5, None)`, so test 2 catches a wrong tie order. PASS.

**2.3** `curves/tasks_fp_per_query_v060_sf_rule.tsv` has 38 lines: the 7 tool lines of `tasks_fp_per_query.tsv` unchanged (they are its lines 1-7), then the 31 lines of `tasks_fp_per_query_v060.tsv`. The target `fp-per-query-v060-sf-rule-sbatch` was added after `fp-per-query-v060-sbatch` and to `.PHONY`. Pilot: array job 56611293, tasks 1 (foldseek) and 10 (kmerseek.dayhoff6.k6.c_max), both COMPLETED. Full run: array job 56611401, 38 COMPLETED, all on the first attempt. The largest MaxRSS was 21.7 GB (task 10) and the longest time was under 1 minute. `fp_per_query_v060_sf_rule/` holds 38 `*.fp_per_query.tsv` and 30 `*.evalue_check.tsv`. PASS.

**2.4** The collector got `--fp-rule`, and `different-superfamily` is allowed only with `--version v060`. It was run with `--collect --version v060 --fp-rule different-superfamily --fp .../fp_per_query_v060_sf_rule` and exited 0. The outputs have the suffix `_v060_sf_rule`, two panels, no fold column, and the axes say "Different-superfamily hits per query". The read-limits and calibration tables were rebuilt with `--suffix v060_sf_rule`.

**2.5**
- a. `tables/scope40_fp_per_query_v060_both_rules.tsv`: 38 names × 3 readings = 114 rows, no missing value.
- b. `docs/scope40-v060-fp-per-query/compare_rules.py` joins the two E-value check tables: 30 settings, 1,950 rows. On 0 rows does the superfamily rule have fewer false hits than the default rule. PASS.
- c. `git status --short` shows no 0.5.0 file and no Part 1 v060 file modified. Rerunning the Part 1 collection with the edited collector rewrote the same five v060 tables byte for byte. The two Part 1 SVGs differed only in their `dc:date` and in matplotlib's random element IDs; the committed copies were put back. PASS.

## Part 3

**3.1** A separate agent in its own worktree, which had not seen this work, recomputed 15 numbered claims from `fp_per_query_v060/` and `fp_per_query_v060_sf_rule/`; its scripts are in `$SCRATCH/indep-check-v060/`. 14 held. One was wrong: the kmerseek setting that changes most between the rules is massspec18.k4.exact (0.000298), not hsdm17.k4.c_max. The bound of 0.0003 holds. None of the files was wrong, so none was changed. The README names no setting there and explains why MMseqs2's readings do not move (whole-number scores, ties). After the README edits, 1.7 b-d and 2.5 a-b were run again: all PASS.
