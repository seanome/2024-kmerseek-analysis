# SCOPe40 false positives per query, kmerseek 0.6.0

A hit in a different SCOP fold is a known wrong answer. If you sort every hit of the 5,713 benchmark queries by score and count those wrong hits down the list, you get false positives per query, the measure Edgar calls FPEPQ (drive5.com/reseek/scop40.html). This folder repeats the kmerseek 0.5.0 curves for the 31 kmerseek 0.6.0 settings. It also counts false hits a second way, Edgar's rule (part 3 below). No search was run again: the 0.6.0 pair tables and the seven comparison tools' existing hit lists were scored again.

The pair tables came from PR 238's run, image `olgabot/kmerseek:0.6.0-rc1-py`. The figures branch's README says the executable reports version 0.6.0. A pair table cannot show which version wrote it.

## 1. Superfamily sensitivity at 0.1, 1 and 10 false positives per query (default rule)

Default rule: a hit is false when the query and the target are in different folds. Sensitivity is the mean, over the 5,713 queries, of the share of each query's superfamily members outside its own family that are found before the cut. The kmerseek rows are sorted by the value at 1. The top two settings differ by 0.0005 at 1 (sdm12.k5.c_max 0.0781, hsdm17.k4.c_max 0.0776). No interval was computed for any value, so this table cannot say which of the two is higher. No curve ends before 10 false positives per query, so no value here is a lower bound (a lower bound would be marked ≥). Source: `tables/scope40_fp_per_query_v060_both_rules.tsv`.

| Name | 0.1 | 1 | 10 |
|---|---|---|---|
| foldseek | 0.2446 | 0.5105 | 0.6463 |
| foldseek_tm | 0.2014 | 0.2977 | 0.5070 |
| 3di_sensitive | 0.0948 | 0.1982 | 0.4010 |
| 3di_exact | 0.0934 | 0.1608 | 0.2184 |
| tea_sensitive | 0.1278 | 0.2801 | 0.4220 |
| tea_exact | 0.1285 | 0.2813 | 0.4249 |
| mmseqs2 | 0.1405 | 0.1542 | 0.1685 |
| kmerseek sdm12.k5.c_max | 0.0612 | 0.0781 | 0.0968 |
| kmerseek hsdm17.k4.c_max | 0.0608 | 0.0776 | 0.0975 |
| kmerseek mmseqs12.k5.c_max | 0.0598 | 0.0717 | 0.0863 |
| kmerseek protein20.k4.c_max | 0.0513 | 0.0627 | 0.0760 |
| kmerseek dayhoff6.k6.c_max | 0.0487 | 0.0612 | 0.0787 |
| kmerseek hsdm17.k5.c_max | 0.0481 | 0.0578 | 0.0707 |
| kmerseek uniprot18.k4.c_max | 0.0467 | 0.0576 | 0.0725 |
| kmerseek wass14.k4.c_max | 0.0426 | 0.0533 | 0.0702 |
| kmerseek wwmj5.k7.c_max | 0.0386 | 0.0499 | 0.0648 |
| kmerseek mmseqs12.k6.c_max | 0.0429 | 0.0491 | 0.0577 |
| kmerseek dayhoff6.k8.c_max | 0.0350 | 0.0415 | 0.0510 |
| kmerseek sdm12.k7.c_max | 0.0347 | 0.0408 | 0.0476 |
| kmerseek gbmr4.k13.c_max | 0.0269 | 0.0353 | 0.0440 |
| kmerseek uniprot18.k5.c_max | 0.0280 | 0.0340 | 0.0406 |
| kmerseek protein20.k5.c_max | 0.0286 | 0.0335 | 0.0400 |
| kmerseek wwmj5.k9.c_max | 0.0228 | 0.0279 | 0.0345 |
| kmerseek aro_hyd_chg_pol4.k8.c_min_x1.1 | 0.0208 | 0.0264 | 0.0366 |
| kmerseek hp_thomas_dill2.k16.c2 | 0.0191 | 0.0261 | 0.0360 |
| kmerseek hp_thomas_dill_no_c2.k16.c2 | 0.0171 | 0.0246 | 0.0338 |
| kmerseek funcgroups8.k7.c_min_x1.1 | 0.0193 | 0.0244 | 0.0316 |
| kmerseek aro_hyd_arg_chg_pol5.k8.c_min_x1.1 | 0.0173 | 0.0224 | 0.0320 |
| kmerseek hp_pbotc_1st_ed_hpc3.k15.c2 | 0.0148 | 0.0223 | 0.0329 |
| kmerseek hp_pbotc_1st_ed2.k17.c_opt | 0.0142 | 0.0205 | 0.0278 |
| kmerseek massspec18.k4.exact (exact setting, ranked by Jaccard index) | 0.0090 | 0.0203 | 0.0400 |
| kmerseek gbmr7.k11.c_min_x1.1 | 0.0158 | 0.0202 | 0.0265 |
| kmerseek hp_thomas_dill2.k18.c2 | 0.0157 | 0.0200 | 0.0267 |
| kmerseek polarity4.k9.c_max | 0.0136 | 0.0196 | 0.0285 |
| kmerseek hp_kyte_doolittle2.k17.c2 | 0.0129 | 0.0179 | 0.0259 |
| kmerseek hp_lehninger_c_nonpolar2.k15.c_max | 0.0125 | 0.0176 | 0.0256 |
| kmerseek hp_lehninger2.k15.c2 | 0.0108 | 0.0159 | 0.0222 |
| kmerseek hp_lehninger_hpc3.k15.c2 | 0.0090 | 0.0147 | 0.0232 |

The exact setting (`massspec18.k4.exact`) is ranked by the Jaccard index of the k-mer sets, not by an E-value. The read-limits table marks it `ranked_by_jaccard = true`. The column is set from the setting's name; it is not a measurement. The plan for this work expected such a list to be cut by E-value while being ranked by another score. That did not happen: step 0.8 found that no pair table was cut near an E-value of 10: the largest `region_evalue` per table is 40,428 to 21,756,515 (246,305 for the exact setting).

Figures: `figures/scope40_fp_per_query_tools_and_kmerseek_v060.{svg,png}` (family, superfamily and fold) and `figures/scope40_fp_per_query_tools_and_kmerseek_v060_sf_rule.{svg,png}`.

## 2. Is kmerseek's reported E-value right?

For each of the 30 settings that report an E-value, we compared the reported E-value cut-off with the measured number of different-fold hits per query at or below it. The rules were fixed before the numbers were seen: ratio = measured / reported; within a factor of 10 means 0.1 ≤ ratio ≤ 10; fewer than 10 false hits is too few to read. Source: `tables/scope40_evalue_calibration_v060.tsv`.

| Reported E-value | Within a factor of 10 | Too few to read | Outside |
|---|---|---|---|
| 0.01 | 28 | 2: aro_hyd_arg_chg_pol5.k8.c_min_x1.1 (8 false hits), gbmr4.k13.c_max (0) | 0 |
| 0.1 | 29 | 1: gbmr4.k13.c_max (0) | 0 |
| 1 | 29 | 1: gbmr4.k13.c_max (0) | 0 |
| 10 | 29 | 0 | 1: gbmr4.k13.c_max (75 false hits, ratio 0.0013) |

At reported E-values of 0.01, 0.1, 1 and 10, the measured count is below the reported one for every setting with at least 10 false hits (28, 29, 29 and 30 settings). This does not hold over the whole grid of cut-offs in `tables/scope40_evalue_check_v060.tsv`: 39 rows from 9 settings have a measured count above the reported one. At or below a reported E-value of 0.0032, eight settings are above it, by up to 55 times (hsdm17.k4.c_max, 10 false hits at a reported 3.2e-5). These rows have only 10 to 19 false hits each, so a few wrong SCOPe labels could explain them; this was not checked. At large cut-offs, hp_lehninger_hpc3.k15.c2 is above it at all 8 cut-offs from 31.6 to 1,778 (by up to 1.92 times, at 562), and hp_pbotc_1st_ed_hpc3.k15.c2 at 316, 562 and 1,000 (by up to 1.20 times). At a reported E-value of 1 the ratio runs from 0.25 (protein20.k5.c_max) to 0.68 (dayhoff6.k6.c_max), and at 10 from 0.29 (protein20.k5.c_max) to 0.85 (hp_lehninger_hpc3.k15.c2). gbmr4.k13.c_max reports E-values far higher than its false hits support: it has no different-fold hit at a reported E-value of 3.2 or below, and its first comes by 5.6. Figure: `figures/scope40_reported_evalue_against_measured_kmerseek_v060.{svg,png}`.

## 3. What the superfamily rule changed

Under the superfamily rule, a hit is also false when the target is in the same fold as the query but in another superfamily. This copies only Edgar's rule for a false hit, not how he averages sensitivity. With this rule, the structure tools' superfamily sensitivity at 1 false positive per query drops (Foldseek from 0.51 to 0.31, TEA sensitive from 0.28 to 0.10). MMseqs2's readings at 0.1, 1 and 10 do not change, but only because of ties: its bit scores are whole numbers, and false hits sort first among equal scores, so each cut lands inside a block of tied false hits and the same true hits sit above it. Its curve does change elsewhere (17,412 of its hits are same-fold, different-superfamily). No kmerseek setting changes by more than 0.0003 at any of the three readings. The E-value calibration counts are the same under both rules. Sources: `tables/scope40_fp_per_query_v060_both_rules.tsv`, `tables/scope40_evalue_calibration_v060_sf_rule.tsv`.

## 4. Checks

Every check is in `CHECKS.md`, with the commands and job ids. In short:

| Step | Check | Result |
|---|---|---|
| 0.4 | 31 settings, exactly one `.exact` | pass |
| 0.5a, c, d, e | all inputs exist; `foldseek.rocx` is a real file | pass |
| 0.5b | the two domain tables are byte-identical | differ in columns only (same 15,177 domains, same order, same SCOP IDs); Olga ruled it a pass |
| 0.6 | the scorer has `--fp-per-query`, `--evalue-grid`, `--only-new`, `--queries` | pass |
| 0.7 | existing tests pass on the untouched checkout | pass |
| 0.8 | every pair table has the needed columns; no null, NaN or infinite scores | pass |
| 1.3–1.5 | pilot and 31 jobs COMPLETED; 38 curve files, 30 E-value checks; n_queries 5,713 everywhere | pass |
| 1.6 | the collector's Python has matplotlib | failed at first; matplotlib and seaborn were installed into `nb275` at Olga's request, then it passed |
| 1.7a | no 0.5.0 file modified | pass |
| 1.7b | the tools' readings match the 0.5.0 table (21 rows) | pass, largest difference 0.0 |
| 1.7c | 38 names | pass |
| 1.7d | no sensitivity goes down along a curve | pass |
| 2.1 | the default rule's output is unchanged by the new code | pass: 4 output files byte-identical on 3 real lists |
| 2.2 | the 3 new tests and all old tests pass; the tie test fails on the old sort | pass |
| 2.3 | 38 jobs COMPLETED; 38 curve files, 30 E-value checks | pass |
| 2.5b | the superfamily rule never has fewer false hits than the default rule (1,950 rows) | pass |
| 2.5c | no 0.5.0 file and no Part 1 v060 file modified | pass |

## 5. What the independent check found

A separate agent, which had not seen this work, recomputed 15 numbered claims from the raw curve files in `fp_per_query_v060/` and `fp_per_query_v060_sf_rule/`. For MMseqs2 it also rebuilt the curve from the full hit list (3,069,501 hits) under both rules. Its scripts are in `$SCRATCH/indep-check-v060/` on Sherlock.

- **Held (14):** file counts and names; n_queries 5,713 everywhere; the tools' files byte-identical to the 0.5.0 run's; every sensitivity reading in section 1 that was checked (the 7 tools, the highest and lowest kmerseek settings, hsdm17.k4.c_max and the exact setting); no curve ending before 10 false positives per query; sensitivity_fold empty under the superfamily rule only; all calibration counts and ratio ranges under both rules; the superfamily rule never having fewer false hits (1,950 rows); no curve going down.
- **Wrong (1):** the claim named hsdm17.k4.c_max as the kmerseek setting that changes most between the rules. The bound (at most 0.0003) holds, but the largest change is massspec18.k4.exact at 1 false positive per query (0.0203 against 0.0200, a change of 0.000298). The text above no longer names a setting.
- **Wording:** the agent showed that MMseqs2's unchanged readings come from tied whole-number scores (section 3 now says so), and that at a reported E-value of 10, gbmr4.k13.c_max is readable but outside a factor of 10 (section 2 now says so).
- **Could not check:** nothing.

## 6. What was not done, and why

- `$SCRATCH/2024-kmerseek-analysis` on Sherlock is missing git objects, so it was not used or repaired. The work was done in a fresh clone at `$SCRATCH/worktrees/scope40-fp-per-query-v060`.
- The SVGs and PNGs were made on Sherlock with Arial copied from Olga's Mac into `~/.fonts`, because Sherlock has no Arial or Liberation Sans. The two E-value figures were drawn again on the Mac from the committed tables, to name the two lines that stand apart (gbmr4, k=13 and hp_lehninger_hpc3, k=15). A redraw without `--collect` also rewrites the two `_at_` tables, with last-digit differences of 0.0001 because it reads curves stored to 6 decimals. Those rewrites were not kept.
- No merged figure and no by-score-column figure for 0.6.0: those curves were not made for 0.6.0.
- Sensitivity under Edgar's own averaging was not computed: his page does not say how he averages.
