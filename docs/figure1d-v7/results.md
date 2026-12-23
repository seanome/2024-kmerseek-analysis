# Figure 1d: how often kmerseek's E-values come true on shuffled queries (v7, kmerseek 0.6.0)

"Figure 1d" is this work's name from the Figure 1 v14 layout. Figure 1 v15 has no calibration panel;
the medians are now Supplementary Fig. 1e (`docs/figure1/SuppFig1_caption.md`).

Panel: `analysis/figure1d-v7/figure/figure1d_calibration.{svg,pdf,png}` (89 × 62 mm).
Supplement: `analysis/figure1d-v7/figure/figure1d_supplement_per_setting.{svg,pdf,png}`
(183 × 120 mm). Tables: `analysis/figure1d-v7/results/tables/`. The plan, fixed before any
search ran, is `analysis_plan.md` in this folder.

## Plain-language note for Olga

An E-value of 1 promises about one chance hit per query. We searched 5,713 shuffled SCOPe40
domains (each shuffled three times, keeping its letter pairs) against the real SCOPe40 database
with 22 alphabet settings, and counted how many unrelated targets came back under each cut-off.
A ratio of 1 means the E-value is right. Below 1, kmerseek reports fewer chance hits than it
promises: the E-values are cautious, so a hit at E = 1 is, if anything, more trustworthy than it
looks.

All three E-values are cautious in the middle of the 22 settings. The step-adjusted run E-value
is the closest to 1 and the flattest: 0.60 to 0.63 at every cut-off from 0.01 to 10. The raw run
E-value sits near 0.38. The Karlin–Altschul E-value rises from 0.30 at 0.01 to 0.59 at 10. With
the raw run E-value, only the 7-letter and 4-letter GBMR alphabets (gbmr7 and gbmr4) give more chance hits than
promised at small cut-offs. With the step adjustment, both still do: gbmr7 (4.4 times at E = 0.0018
and 3.4 times at E = 0.01) and gbmr4 (2.5 times at E = 0.0018, 1.2 times at E = 1, and above 1 up
to E = 5.6). So do polarity4.k9 (up to 1.35 times from E = 0.001 to 0.1),
aro_hyd_arg_chg_pol5.k8 (at E = 0.0018) and hp_kyte_doolittle2.k17 (at E = 0.001 and 0.0018). The Karlin–Altschul E-value is never above 1 in any setting, but for
gbmr4 it finds no chance hit at all up to E = 3.2, so it is far too cautious there.

The Karlin–Altschul E-value also ranks real relatives better. When each score's cut-off is set
so that every score gives the same number of chance hits per query, on regions with all three
E-values, the Karlin–Altschul E-value finds more same-superfamily relatives than the step-adjusted run E-value in all 22
settings: a median 5.2 times as many at 1 chance hit per query (range 2.7 to 7.9), 8.6 times at
0.1 and 13 times at 0.01. The step adjustment changes how many chance hits a cut-off lets
through, but hardly changes which relatives are found at a fixed chance-hit rate.

## Figure legend (caption)

**d**, Chance hits observed per query divided by the number the E-value promises, against the
E-value cut-off. Queries are 5,713 SCOPe40 domains, each shuffled three times keeping its
dipeptide counts, searched with kmerseek 0.6.0 against the 15,177 real SCOPe40 domains; a
query's own source domain is not counted. Each point is the median over 22 alphabet settings
(one per alphabet). A value of 1 (dashed line) means the E-value is exact; below 1 means fewer
chance hits than promised. Purple circles, raw run E-value; orange triangles, run E-value
multiplied by the step factor (1 − p)/(−ln p), where p is the region's chance that two aligned
letters match; dark teal squares, Karlin–Altschul E-value. All three are computed on the same
regions (regions where all three exist), and each query–target pair is counted once, at its
best region for that score. The observed count is therefore of query–target pairs, while each
E-value is computed for a single region. Shaded bands, 95% intervals from 1,000 bootstrap draws that
resample SCOP folds. Open markers, fewer than 20 chance hits expected per setting.

Supplementary figure: **a–c**, every one of the 22 settings (grey) with the median (colour) for
each score. **d–f**, the median for regions where all three scores exist (solid line, filled
markers) and for every region that has that score (dotted line, no markers). For the
Karlin–Altschul E-value the two coincide, because every region with a Karlin–Altschul E-value
also has a run E-value.

## Results paragraph

On 5,713 shuffled SCOPe40 queries (three dipeptide-preserving shuffles each) searched
against the 15,177 real SCOPe40 domains, all three kmerseek E-values returned fewer chance hits
than they promised (Fig. 1d). The median over 22 alphabet settings of observed / expected chance
hits was 0.61 for the step-adjusted run E-value at E ≤ 1 (95% fold-bootstrap interval
0.59–0.64), 0.39 for the raw run E-value (0.37–0.41) and 0.49 for the Karlin–Altschul
E-value (0.44–0.54). The step-adjusted value stayed between 0.60 and 0.63 from E = 0.01 to
E = 10, while the Karlin–Altschul value rose from 0.30 to 0.59 over the same range. At every
cut-off tested (0.01, 0.1, 1 and 10) the step-adjusted E-value was closer to 1 than the raw
run E-value in all 1,000 bootstrap draws. On regions with all three E-values, at E ≤ 1, 19 of 22 settings gave a step-adjusted
ratio between 0.5 and 2, against 4 of 22 for the raw run E-value and 9 of 22 for the
Karlin–Altschul E-value. With the raw run E-value, only the two GBMR settings returned more
chance hits than promised at small cut-offs; with the step-adjusted one, gbmr7.k11 (4.4 times at
E ≤ 0.0018, 1.5 times at E ≤ 1), gbmr4.k13 (2.53 times at E ≤ 0.0018, 1.24 times at E ≤ 1,
above 1 up to E ≤ 5.6), polarity4.k9, aro_hyd_arg_chg_pol5.k8 and
hp_kyte_doolittle2.k17 did. At the same number of chance hits per query, on regions with
all three E-values, the Karlin–Altschul E-value found a median 5.2 times as many same-superfamily relatives among real
queries as the step-adjusted run E-value at 1 chance hit per query (range 2.7–7.9 times; higher
in all 22 settings at every rate tested).

## Methods paragraph

Queries were the 5,713 SCOPe 2.08 ASTRAL 40% domains of the Foldseek benchmark list. Each was
shuffled three times (seeds 1, 2 and 3) keeping its dipeptide counts, and the real and shuffled
sets were searched against the 15,177 real domains with kmerseek 0.6.0 (Docker image
`olgabot/kmerseek@sha256:9f804041…`), with `--pr-same-from region-length-scaled`, the PR 249
extension settings (each setting's mismatch penalty and x-drop, listed in `settings_flags.tsv`)
`--max-evalue inf`, so that no E-value filter removed any region, and `--min-shared-kmers 2`,
kmerseek's default, which drops every pair that shares only one k-mer. kmerseek fits the
Karlin–Altschul K and r_database with one shared k-mer allowed (`calibration_filters`,
`src/rust/search.rs:1765`, v0.6.0), and the run E-value formula has no term for the filter. The
filter can therefore only lower the observed / expected ratios. How much of the Karlin–Altschul
gap below 1 it explains was not measured with kmerseek. Each
of the 22 alphabets was used at one k-mer size and one mismatch penalty, chosen earlier
by superfamily ROC on the same 5,713 real queries: the highest superfamily sensitivity up to the
first different-fold hit, ranked by the mixed `region_evalue` kmerseek reports
(`inventory-scope40-v060.md`). Three E-values were read for each region: the raw run
E-value (`region_run_evalue`), the step-adjusted run E-value, which multiplies it by
(1 − p)/(−ln p), where p is the region's chance that two aligned letters match
(`region_pr_same`), and the Karlin–Altschul E-value (`region_ka_evalue`, single regions only;
chains are kept apart). For each query–target pair each score's minimum was taken over regions
that had all three values. A query's own source domain was not counted as a target. For a cut-off
t, the ratio R = (pairs with E ≤ t, summed over seeds) / (3 × 5,713 × t), and the figure shows
the median of R over the 22 settings at 17 cut-offs from 0.001 to 10. 95% intervals come from
1,000 bootstrap draws that resample the 114 SCOP folds the queries come from (random seed
20261219). Points with fewer than 20 expected chance hits per setting are drawn open. For the
sensitivity comparison, each score's cut-off was set on four of five groups of SCOP folds to give
0.01, 0.1 or 1 chance hit per query (shuffled queries) or different-fold hit per query (real
queries), and the share of same-family, same-superfamily and same-fold pairs found was counted on
the fifth group. Search outputs were reduced while streaming by `bin/reduce_regions.py`, checked
against an independent count (30 of 30 counts equal on two settings) and against the
release's own `region_evalue` for every step-adjusted region (largest relative difference
5.4 × 10⁻¹⁶).

## Numbers

All primary values below are matched regions (all three scores present), median over 22
settings, 95% fold-bootstrap interval in brackets. Source:
`analysis/figure1d-v7/results/tables/ratios_median.tsv`.

| E-value cut-off | Raw run | Step-adjusted run | Karlin–Altschul | Expected chance hits per setting |
|---|---|---|---|---|
| 0.001 (open marker) | 0.38 [0.28, 0.50] | 0.67 [0.50, 0.76] | 0.20 [0.09, 0.28] | 17 |
| 0.01 | 0.41 [0.36, 0.46] | 0.61 [0.55, 0.67] | 0.30 [0.24, 0.35] | 171 |
| 0.1 | 0.38 [0.35, 0.40] | 0.63 [0.60, 0.65] | 0.38 [0.33, 0.43] | 1,714 |
| 1 | 0.39 [0.37, 0.41] | 0.61 [0.59, 0.64] | 0.49 [0.44, 0.54] | 17,139 |
| 10 | 0.37 [0.35, 0.39] | 0.63 [0.61, 0.65] | 0.59 [0.55, 0.64] | 171,390 |

Settings with R between 0.5 and 2 (`within_band.tsv`), out of 22:

| Cut-off | Raw run | Step-adjusted run | Karlin–Altschul |
|---|---|---|---|
| E ≤ 1 | 4 (18 below 0.5) | 19 (3 below) | 9 (13 below) |
| E ≤ 10 | 6 (16 below) | 21 (1 below) | 17 (5 below) |

No setting is above 2 at E ≤ 1 or E ≤ 10 for any score. These counts, and "19 of 22" above, are
for regions with all three scores. Over every region with a step-adjusted E-value, 21 of 22
settings are within 0.5 to 2 at E ≤ 1 and all 22 at E ≤ 10; the raw run and Karlin–Altschul
counts do not change.

Paired contrasts of distance from 1, |R − 1| (`contrasts.tsv`; negative = first score closer to 1):

| Cut-off | step − raw | KA − raw | KA − step |
|---|---|---|---|
| 0.01 | −0.20 [−0.26, −0.16] | +0.12 [+0.05, +0.18] | +0.32 [+0.25, +0.39] |
| 0.1 | −0.25 [−0.28, −0.23] | +0.00 [−0.05, +0.04] | +0.25 [+0.20, +0.30] |
| 1 | −0.22 [−0.24, −0.22] | −0.11 [−0.14, −0.07] | +0.12 [+0.09, +0.16] |
| 10 | −0.26 [−0.26, −0.25] | −0.22 [−0.26, −0.20] | +0.03 [+0.00, +0.07] |

The same contrasts over every region that has a given score (not only regions with all three)
are within 0.02 of these (`contrasts.tsv`, rows ending `_o`).

Per seed, median R at E ≤ 1 (`ratios_by_seed.tsv`): raw run 0.379, 0.390, 0.388; step-adjusted
0.612, 0.618, 0.608; Karlin–Altschul 0.483, 0.491, 0.491 for seeds 1, 2, 3.

Other scores, E ≤ 1, median over 22: the E-value of a chain of regions (`ka_chain`, kept apart)
0.010; the mixed `region_evalue` kmerseek reports 0.50.

Settings above 1 at a cut-off with at least 20 expected hits (`ratios_by_setting.tsv`):
gbmr7.k11 step-adjusted (up to 4.36, above 1 up to E = 10) and raw run (up to 2.71, up to
E = 1); gbmr4.k13 step-adjusted (up to 2.53, up to E = 5.6) and raw run (up to 1.57, up to
E = 0.1); polarity4.k9 step-adjusted (up to 1.35, up to E = 0.1); hp_kyte_doolittle2.k17 and
aro_hyd_arg_chg_pol5.k8 step-adjusted at E = 0.0018 only (1.12 and 1.02). The Karlin–Altschul
E-value is below 1 everywhere; for gbmr4.k13 it gives 0 chance hits up to E = 3.2 and R =
0.0002 at E = 10. Queries with the most chance hits at E ≤ 1, three seeds pooled
(`counterexamples_queries.tsv`): d2qxxa_ with 25 step-adjusted hits in gbmr7.k11; d4he7a_ with
22 Karlin–Altschul hits in funcgroups8.k7. (The committed table predates the fixed tie order in
`analyze.py`; a rebuild with `sbatch jobs/analyze.sbatch` may list a different query where two
tie for fifth place. The two queries quoted here are not tied.)

Robustness set, 8 other settings, reported apart (`ratios_median.tsv`, set = robustness), E ≤ 1:
raw run 0.23 [0.22, 0.24], step-adjusted 0.61 [0.59, 0.62], Karlin–Altschul 0.31 [0.29, 0.32].
Step-adjusted within 0.5–2: 6 of 8 at E ≤ 1, 8 of 8 at E ≤ 10.

Coverage (`coverage.tsv`): the median setting has all three scores on 99.5% of its pairs. The
lowest are the four settings whose name has c_min, the label for their mismatch penalty: funcgroups8.k7 48%, gbmr7.k11 60%, aro_hyd_arg_chg_pol5.k8 70%,
aro_hyd_chg_pol4.k8 83% (shuffled seed 1; the other seeds and the real queries are within 2
points). Every search's row count equals the rows the reducer read, every step-adjusted region
matches `region_evalue` (0 mismatches; up to 95.5 million such regions in one search,
largest relative difference 5.4 × 10⁻¹⁶), and every
Karlin–Altschul region matches `region_evalue`.

Real queries, different-fold hits per query divided by the cut-off (`real_proxy.tsv`; a target
in a different SCOP fold stands in for an unrelated one, and some are real relatives): at E ≤ 1,
raw run 0.41, step-adjusted 0.70, Karlin–Altschul 0.57.

Relatives found at a matched chance-hit rate (`sensitivity_burden.tsv`, cut-offs set by
shuffled chance hits on 4 of 5 fold groups and tested on the 5th; share of all same-family or
same-superfamily pairs, pooled over queries; median over 22 settings):

| Chance hits per query | Score | Family | Superfamily | Held-out chance hits per query |
|---|---|---|---|---|
| 0.01 | Raw run | 0.11% | 0.038% | 0.0100 |
| 0.01 | Step-adjusted | 0.11% | 0.038% | 0.0100 |
| 0.01 | Karlin–Altschul | 1.10% | 0.36% | 0.0100 |
| 0.1 | Raw run | 0.25% | 0.083% | 0.100 |
| 0.1 | Step-adjusted | 0.25% | 0.083% | 0.100 |
| 0.1 | Karlin–Altschul | 1.44% | 0.50% | 0.100 |
| 1 | Raw run | 0.55% | 0.19% | 1.000 |
| 1 | Step-adjusted | 0.55% | 0.19% | 1.000 |
| 1 | Karlin–Altschul | 2.05% | 0.74% | 0.999 |

Same-superfamily pairs found by the Karlin–Altschul E-value divided by those found by the
step-adjusted E-value, at the same rate: median 13.0 (range 5.3–30.5) at 0.01, 8.6 (3.7–12.4)
at 0.1, 5.2 (2.7–7.9) at 1 chance hit per query; higher in 22 of 22 settings at each rate. These
use only regions with all three E-values. Over every region that has each score, the medians are
10.6, 6.8 and 4.4; in the 8 robustness settings they are 5.4, 4.2 and 2.7. All
held-out cut-offs of the 22 settings could be reached (1,056 rows, each with one cut-off per
fold group, 5 per row; none blocked by ties). Using real different-fold hits
instead of shuffled hits to set the cut-off gives the same order (medians within 0.1
percentage points; single settings differ by more).

These shares are small because they pool all 123,785 same-family and 272,720 same-superfamily
pairs of the 5,713 queries, and large families dominate the pool. A check on protein20.k4,
Karlin–Altschul E ≤ 10: pooled family share 4.7% (5,828 of 123,785 pairs), mean of each query's
own share 11.7%.

## Provenance

- Binary: kmerseek 0.6.0 release image `olgabot/kmerseek@sha256:9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6`
  (revision 7adb89a), pulled in Slurm job 56443221. Every result here is from the release;
  none is from 0.6.0-rc1.
- Reused, after the parity check in `parity-pilot.md` (jobs 56443606, 56443609, 56443879:
  0 differing values on 958,347 and 491,313 rows): the v0.6 SCOPe40 indexes and their stored
  Karlin–Altschul fits, and the seed-1 shuffled FASTA (remade byte-identically in job 56444163).
  The check of the seed-1 shuffles is in `analysis/figure1d-v7/results/shuffle_seed1_check.json` (all
  5,713 keep their dipeptide counts). `make_shuffles.sbatch` writes the checks for seeds 2 and 3 on
  Sherlock, and stops if one fails.
- Made new: shuffles for seeds 2 and 3 (job 56444163; commands in
  `$SCRATCH/scope/results-scope40-v060-release-fig1d/inputs/shuffles/commands.txt`); all
  120 searches (22 primary + 8 robustness settings × 3 shuffled seeds + real), Nextflow head
  jobs 56444148 (44 tasks) and 56444243 (76 tasks), all completed on the first attempt;
  analysis job 56451807.
- Outputs on Sherlock: `$SCRATCH/scope/results-scope40-v060-release-fig1d/{searches,analysis}`.
  Compact tables copied to `analysis/figure1d-v7/results/tables/`.
- Allocated CPU time (sacct): searches 138.9 CPU-hours, image pull, pilots, shuffles and
  Nextflow heads 6.1, analysis 14.4; about 159 CPU-hours in all.
- The numbers were committed in 6f562a0e (2026-12-19). The commit of the code that ran on Sherlock
  was not recorded: the folder was copied there with `rsync`. In git, the search code before the
  run is a50a341b and the analysis code 7f538f72.
- Rebuild: push the branch, then in a clone on Sherlock run `git pull --ff-only`, write down
  `git rev-parse HEAD`, and from `analysis/figure1d-v7/`:

  ```bash
  cp ../../docs/figure1d-v7/settings_manifest.json .
  mkdir -p logs   # the jobs write their logs here, and Slurm does not make the folder
  img=$(sbatch --parsable jobs/pull_image.sbatch)
  shuf=$(sbatch --parsable --dependency=afterok:$img jobs/make_shuffles.sbatch)
  main=$(sbatch --parsable --dependency=afterok:$shuf --export=ALL,TASKS=tasks_primary.tsv jobs/run_searches.sbatch)
  extra=$(sbatch --parsable --dependency=afterok:$shuf --export=ALL,TASKS=tasks_extra.tsv,RUN=extra jobs/run_searches.sbatch)
  sbatch --dependency=afterok:$main:$extra jobs/analyze.sbatch
  ```

  `make_shuffles.sbatch` and `run_searches.sbatch` read SCOPe40 and its seed-1 shuffle from the
  folders of an earlier run on `$SCRATCH` (`IDS`, `OLD1`, `REAL_SRC` and `SHUF_SRC` in the two
  scripts), and the shuffle runs in the image of kmerseek 0.6.0-rc1. The searches also need the
  v0.6 indexes. If `$SCRATCH` was cleaned, put these back first.

  A search that fails for good does not stop the others. `analyze.py` then writes the tables and
  ends with an error that names each missing search. Copy the new tables from
  `$SCRATCH/scope/results-scope40-v060-release-fig1d/analysis/` to
  `analysis/figure1d-v7/results/tables/`, except `shuffled_hits_by_query.parquet`. Then on the
  laptop run `python analysis/figure1d-v7/bin/plot_panel_d.py --results
  analysis/figure1d-v7/results/tables --out analysis/figure1d-v7/figure`.
- The low-complexity tables and the composition-rule study in the plan are in this branch too
  (merged in commit 44feae15): write-up in `composition-rules.md` in this folder, tables in
  `data/figure1d-v7/lowcomplexity/`, code in `scripts/figure1d-v7/lowcomplexity/` and
  `analysis/figure1d-v7/bin/analyze_composition.py`.
