# Inventory: SCOPe40 kmerseek 0.6 work, for Figure 1d (three-score calibration)

Read-only inventory, 2026-12-19. Nothing was changed, submitted or pushed. Sherlock reads
followed `/etc/agents/AGENTS.md` (login node sh04-ln03, metadata and small files only).

## Answer in one paragraph

Every existing SCOPe40 0.6 output, real and shuffled, stores one row per query-target pair
with each score column reduced to its own minimum. The per-region rows were piped straight
into `collapse_pairs.awk` and never written to disk; no work directory keeps them. The stored
pair tables have no `region_pr_same`, no run length L, no agreeing count, no coordinates, no
`region_evalue_source`. All runs used the 0.6.0-rc1 image (kmerseek commit 7fc7174), which
still had the 0.5 pre-filters (`--max-query-pvalue 0.05`, `--min-region-score 1.3`). The
release removed those filters and added `--max-evalue` (default 10). So the RC1 tables are
filtered by a rule the release does not have, and the step-adjusted run E-value cannot be
rebuilt from them. Figure 1d needs a new search on the release binary for the shuffled
queries, and for the real queries if the secondary question is answered. The indexes and KA
fits can very likely be reused, after a check.

## 1. PR 249 and related PRs

| PR | head | state | what matters for 1d |
|---|---|---|---|
| 249 | `0e27721` (content commit `e7f1a4a3`, fixes `70695576`, `0e27721`) | open | 31-task list, per-alphabet selections, provenance; no new searches |
| 238 | `d18b651c` | open | the pipeline: `main.nf` at `3e41efcc` is what ran on Sherlock (blob hashes match); `collapse_pairs.awk` `e3be706`, `score_scope40_setting.py` `f6adf9d` |
| 240 | `be36a58e` | open | 0.5 vs 0.6 comparison; selects by **family** score (not superfamily like 249) |
| 232 | `d09b7253` | open | `scope40_curves.py` with `--evalue-grid`, `--queries`; `tables/scope40_evalue_check.tsv` (0.5.0 data; wrong hit = different fold, 5,713 queries, `side="right"` so cut-off is inclusive) |
| 233 | `5063b63d` | open | post hoc two-constant fit of the run E-value (0.5.0) |
| 234 | `003d0b56` | open | negative result: fitting inside kmerseek (PR 173) does not calibrate |
| 236 | `adc5c231` | open | counts `run_step` as a run source in nb252 helpers |
| nb344 | main `56596430` | merged | human-proteome dipeptide / composition / window-10 decoys, image `2026-10-18-nb344-0a22970` (pre-0.6). Per-region files stay on Sherlock in `$SCRATCH/2024-kmerseek-analysis-nb344/run/results/regions/`. Not SCOPe; useful for decoy definitions only. |

PR 249 `docs/scope40-v060/`:

- `tasks.txt`: 31 settings. **`massspec18.k4.exact` is the only exact-only task.** The other 30
  are extended (penalties `c_max`, `c_min_x1.1`, `c2`, `c_opt`).
- `selections.json`: `curves` = 23 settings, one per alphabet (the superfamily selection);
  `only_pairs` = 16; `all` = 31. For massspec18 the selection is the exact search, so the
  primary matched comparison has **22 alphabets**. massspec18's best extended setting would
  be `k4.c_min_x1.1` (superfamily score 0.0204 vs 0.0215 exact); per the spec it is excluded,
  not swapped.
- **The selection was made on real SCOPe performance.** I recomputed it from
  `settings.tsv.gz`: for each alphabet, the setting with the highest superfamily
  `auc_ref_db` (sensitivity up to the first different-fold hit, 5,713 real queries, ranked
  by the mixed `region_evalue`; exact ranked by Jaccard). All 23 match `selections.json`.
- `provenance.json`: image `olgabot/kmerseek:0.6.0-rc1-py`, binary prints 0.6.0, scoring
  jobs 56234742 and 56235967, FASTA sha256 `e6d3213b…`, `"shuffled_controls": "unavailable"`.
  **This is now stale**: a shuffled run of all 31 tasks finished on Dec 18 (section 3).
- `scripts/scope40-v060/score_existing.sbatch`: runs the PR 232 scorer over the 31 pair
  tables, ranking by `region_evalue` (Jaccard for the exact task). Writes per-query and
  true-pair curves only, no `--evalue-grid`.
- `prepare_controls.sh` prints a plan for 16 searches; the real launch used all 31.

## 2. `$SCRATCH/scope/results-scope40-alphabet-ksize-v060`

- `scope_domains.tsv`: 15,177 rows, unique `domain_id`, columns domain_id, scop_id,
  scop_class, scop_fold, scop_superfamily, scop_family. (The PR 249 copy has only
  domain_id and scop_id.)
- `pairs/`: 1,696 `*.pairs.parquet` (all settings). Schema: `query_domain`, `target_domain`
  (Enum) plus 23 Float64 score columns: query_poisson_pvalue, region_tail_probability,
  region_evalue, region_ka_evalue, region_run_evalue, mean/sum_matched_kmer_freq,
  containment, max_containment, containment_target_in_query, f_weighted_target_in_query,
  jaccard, n_intersecting_hashes, query_tfidf, query_enrichment, region_poisson_score,
  region_enrichment, region_tfidf, region_mean_idf, region_n_shared_kmers, region_length,
  region_ka_bits, region_n_chained. **Pair minima only**, each column reduced on its own
  (smallest for probabilities, largest for the rest), so values in one row can come from
  different regions. Row counts (metadata): hp_lehninger2.k15.c2 49,159,868;
  protein20.k4.c_max 22,137,903; dayhoff6.k6.c_max 132,033,436; gbmr4.k13.c_max 17,603,915;
  polarity4.k9.c_max 68,424,651; protein20.k5.c_max 576,290; massspec18.k4.exact 60,367,575.
- `scores/`: 6,784 files = 1,696 x {auc.tsv, bands.tsv, fit.txt, log}. The log holds the
  kmerseek parameters and the KA fit line; `fit.txt` the KA line.
- `indexes/`: 300 RocksDB indexes named `scope40.<alphabet>.k<k>.pr-same-from-region-length-scaled.kmerseek.rocksdb`,
  each with `calibrated.C<penalty>` markers and `ka_survival.C<penalty>.csv` fit tables.
- Launch dir: `$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-all`
  (head job 55957590, Dec 15, exit 0; trace `scope40_v040.2026-12-15-1033.trace.txt`;
  `work/` is 682 GB). That clone's `.git` points to a missing
  `2024-kmerseek-analysis-midi06/.git/worktrees/...`, so `git` fails there; I matched
  `main.nf` to commit `3e41efcc` by blob hash instead.

How the pairs were made (`main.nf` `searchAndScore`, PR 238): `kmerseek search ... |
collapse_pairs.awk directions.csv - > pairs.csv`, then `score_scope40_setting.py --pairs
pairs.csv ... --pairs-parquet`, then `rm -f pairs.csv`. Only columns listed in the scorer's
`SCORES` survive the awk step; `region_pr_same`, `region_run_length`, `region_n_mismatches`,
`region_evalue_source`, coordinates and subsequences are dropped before anything is written.
Spot checks of work dirs (real `53/98c205…` hp_lehninger2, shuffled `7a/453d3f…`) and a
`find` for `*.csv` in both work trees: only `directions.csv`, `raw_rows.txt`, the pair
parquet, scores and logs. **No per-region rows with region_run_evalue, region_ka_evalue,
region_pr_same, L or A survive anywhere for the PR 249 settings.**

## 3. Shuffled and reversed controls

**0.6 shuffled (found, not in PR 249's docs)**:
`$SCRATCH/scope/results-scope40-alphabet-ksize-v060-figure-shuffled-k2-seed1`, launch dir
`.../runs/v060-figure-controls-shuffled` (head job 56306031, Dec 18 04:33-08:12, exit 0).
- All **31** PR 249 tasks, `--searches` list identical to `tasks.txt`; all 31 COMPLETED on
  attempt 1 (trace `scope40_v040.2026-12-18-0433.trace.txt`).
- Queries: all 15,177 domains, dipeptide-preserving shuffle (`shuffle_k 2`), **seed 1 only,
  one replicate per query**. Report: 15,177 composition-preserved, 15,177
  dipeptide-preserved, 1 identical to its input, 0 too short. Names kept, so SCOP labels
  carry over and the shuffled copy of X against real X is skipped as a self hit by the
  scorer. Script: `nextflow-runs/scope40-lowcomplexity-null/bin/shuffle_fasta.py`.
- Same RC1 image, same `--pr_same_from region-length-scaled`, `--index_dir` = the real run's
  indexes, same filters: `--threshold 0 --min-shared-kmers 2 --max-query-pvalue 0.05
  --min-region-score 1.3`. **No `--max-evalue inf`**: RC1 had no such flag; it had the
  Poisson pre-filters instead.
- Outputs: 31 pair-minima parquets (same schema as above), scores, `scope40_v060_auc.tsv`.
  No `scope40_curves.py` / `--evalue-grid` outputs exist for these.
- Region rows read and pairs kept (shuffled, per setting) range from 637,737 / 471,612
  (protein20.k5) to 743,121,683 / 131,285,821 (dayhoff6.k6); hp_lehninger2.k15.c2 85.2 M /
  48.1 M.
- The seed-1 shuffled FASTA is byte-identical (md5 `5ba8247d…`) across the v040, v050, v051
  and v060 runs. **No other seed exists for SCOPe40.**

**Reversed**: only 0.5.0, `results-scope40-alphabet-ksize-v050-reversed` (48 searches,
`scope40.reversed.fa`), launched from `$SCRATCH/2024-kmerseek-scope40-controls/.../runs/v050-controls-reversed`.
PR 238 defines a `run-v060-controls-reversed` target, but no 0.6 reversed run exists.
Older shuffled: v050 (48 searches), v051 combine-lowk (8), v040 (scores only, no pairs).

## 4. The 15,177 / 5,737 / 5,713 cohort

- 15,177 = all domains in `astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa` / `scope_domains.tsv`.
- 5,737 "eligible" = domains with at least one other member at all three levels: same
  family, same superfamily outside the family, same fold outside the superfamily
  (`is_query` in `scope40_curves.py`, following Foldseek's `bench.noselfhit.awk`). I
  recomputed 5,737 from `scope_domains.tsv`.
- 5,713 = the IDs in `data/tea_scope40_rocx_files/foldseek.rocx` (main). All 5,713 are
  eligible; 24 eligible are missing from the rocx (17 two-chain `g…` domains, plus
  d2bbva_, d3bvxa1-3, d3cu7a6, d3ljqa_, d6a1ia1).
- **`v5-source/queries.txt` is exactly the 5,713** (5,713 unique IDs, zero differences
  from the rocx NAME column).

## 5. Binary, image, index and KA fits

- Every 0.6 SCOPe40 output (real, shuffled, cys2 pilot) used `docker.io/olgabot/kmerseek:0.6.0-rc1-py`,
  base digest `sha256:f7fc3df4…`, label `org.opencontainers.image.revision`
  `7fc717401f1b08f7454641ded436677ac0b9efb8` (2026-12-15). Local `.img` sha256 `c3f4d861…`.
  Binary prints `kmerseek 0.6.0`; indexes say "Index built by kmerseek: 0.6.0".
- Release tag `v0.6.0` = `7adb89a` (merge of PR 178). `defb2b07` is its ancestor; the only
  difference is two `.github` files. RC1 `7fc7174` is also an ancestor.
- RC1 -> release source diff: `index.rs` comment-only (13 lines), `main.rs` 113, `search.rs`
  ~500 lines, tests. Main change: `9ef846d` "Filter search hits by region E-value only
  (`--max-evalue`, default 10)" removed `--max-query-pvalue`, `--min-region-score`,
  `--max-pvalue` and the columns query_poisson_pvalue, region_poisson_score,
  region_tail_probability. Both RC1 and release write region_run_length, region_pr_same,
  region_n_mismatches, region_ka_evalue, region_run_evalue, region_run_evalue_midp,
  region_evalue, region_evalue_source (`ka`, `ka_chain`, `run_step`).
- Consequence: the PR 238 `searchAndScore` command passes `--max-query-pvalue` and
  `--min-region-score`, which the release CLI no longer accepts. It must be edited before it
  can run on the release.
- No release image is in `$SCRATCH/apptainer-cache` (only `0.6.0-rc1`, `0.6.0-rc1-py` and
  older builds). Its tag and digest still need to be found and checked.
- KA fits: for all 30 extended tasks the index has `ka_survival.C<penalty>.csv` and the
  search log says the fit was "stored in the index" (500 queries; 600 for gbmr7). K prints
  as 0.0000 for aro_hyd_arg_chg_pol5.k8, funcgroups8.k7, gbmr4.k13 and gbmr7.k11 (tiny but
  non-zero, e.g. gbmr4 K = 2.38e-5). gbmr4.k13's fit is poor: rms 0.298, r_database 0.26.
  massspec18.k4.exact has no fit (exact search). hp_lehninger2.k15 has no fit at C 1.006
  (only that penalty; C 2.0, the selected one, is fitted).

## 6. Slurm and storage now (2026-12-19)

- `squeue -u olgabot`: 3 jobs, all PENDING, all Figure 1b downloads (`fig1b-dl-uniref50`
  56442525, `-uniref90` 56442535, `-uniref100` 56442538; 12 h, 2 CPU, 4 GB). No SCOPe jobs.
- `sh_quota`: SCRATCH 85.3 / 100 TB (85%), 5.8 M / 20 M inodes; GROUP_SCRATCH 3.2 / 100 TB;
  GROUP_HOME 412 GB / 1 TB; HOME 5.6 / 15 GB.

## Reuse or rerun, per field needed

| field | exists? | reuse? |
|---|---|---|
| domain list, SCOP labels, 15,177 / 5,737 / 5,713 | yes | reuse |
| seed-1 dipeptide shuffled FASTA + report | yes | reuse as replicate 1; seeds 2-3 must be made |
| indexes for the 22 selected extended settings | yes (RC1-built) | very likely reuse: index code unchanged RC1->release except comments; prove by searching a few hundred queries with both binaries and comparing region rows |
| KA fit (K, r_database) per setting | yes, in index | reuse with the index, after the same check |
| query/target IDs per pair | yes | only as pair keys |
| raw `region_run_evalue` per region | no (pair minimum only) | rerun |
| `region_pr_same` (p) per region | no | rerun |
| step-adjusted run per region | no; cannot be rebuilt from pair minima | rerun |
| `region_ka_evalue` per region, and ka vs ka_chain | no (pair minimum only, chain label lost) | rerun |
| L (`region_run_length`), A (`region_length - region_n_mismatches`), coordinates | no | rerun |
| uncensored candidates (`--max-evalue inf`, no Poisson pre-filters) | no: RC1 applied query p <= 0.05 and region score >= 1.3 | rerun |
| pair-minimum raw run and KA on shuffled queries | yes (RC1, pre-filtered, unmatched) | only as a cross-check of the rerun, not for the figure |
| real-query 3-score per-region data (secondary question) | no | rerun (same reasons) |
| reversed 0.6 control | no | separate run if wanted |
| sacct resource history | yes | use for asks |

## Smallest rerun that gives the three scores per region on shuffled queries

1. Pin the release image (tag + digest, built from `7adb89a`/`defb2b07`), confirm `kmerseek
   search --help` has `--max-evalue` and no Poisson flags.
2. Equivalence check (one short job): for 2-3 settings, search ~200 shuffled queries with the
   RC1 and release binaries on the existing index. Same regions and same
   `region_ka_evalue` / `region_run_evalue` / `region_pr_same` where both report them
   would show the indexes and fits can be reused.
3. Edit the search command: drop `--max-query-pvalue` / `--min-region-score`, add
   `--max-evalue inf`, keep threshold 0, min-shared-kmers 2, the same extension, chaining
   and `--ka-queries 0`, `--pr-same-from region-length-scaled`. Replace `collapse_pairs.awk`
   with a streaming reducer that, per region, keeps query, target, coordinates, L, A, p,
   raw run, KA, region_evalue, source, chain count; computes step-adjusted run; and writes
   (a) per-pair minima of each score, over all scoreable regions and over the matched
   regions (all three valid), and (b) region-level counts on the cut-off grid. Writing every
   region row is not practical: RC1 shuffled dayhoff6.k6 already had 743 M region rows
   after pre-filters, and removing the filters will add more.
4. Run the 22 selected extended settings (one per alphabet, massspec18 excluded) on seed 1
   (reuse the FASTA), then seeds 2 and 3.

CPU estimate from sacct of the Dec 18 RC1 shuffled run (jobs 56307068-56307139; Sherlock
billed CPUs grow with memory, so these are allocated CPU-hours):

| set | settings | allocated CPU-h per seed | sum of wall-clock h per seed | largest single task |
|---|---|---|---|---|
| all 31 tasks | 31 | 252 | 29.3 | dayhoff6.k6: 3 h 19 m, 84 GB peak |
| 22 selected extended | 22 | 246 | 27.0 | same |
| 3 alphabets of panel b (protein20.k4, dayhoff6.k6, hp_lehninger2.k15) | 3 | 63 | 4.7 | dayhoff6.k6 |

Three dipeptide shuffles of the 22 settings: about 740 allocated CPU-h, plus the same again
if the real queries are rerun. Three tasks are most of the cost (dayhoff6.k6 203k, wass14.k4
155k, hsdm17.k4 144k CPU-s per seed). These figures are lower bounds. Removing the
pre-filters will raise region counts, run time and memory by an amount that is not known
yet. The step 2 check on ~200 queries should measure that factor before the full run.
Cys2 is not in PR 249; only a two-search masked pilot exists
(`results-scope40-alphabet-ksize-v060-cys2-pilot`).
