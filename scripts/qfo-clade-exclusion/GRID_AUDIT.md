# Alphabet and k-size audit

Checked against cluster configuration files and traces on 2026-12-17. This covers the current 0.6 comparison runs, not every historical notebook or version. A successful search for a pair does not establish completion of every species, replicate or search arm.

| Alphabet | QFO full 0.6 | SCOPe 0.6 | Time-split 0.6 | Revised shared grid |
| --- | --- | --- | --- | --- |
| aro_hyd_arg_chg_pol5 | — | 8–17 | — | 10–17 |
| aro_hyd_chg_pol4 | — | 8–18 | — | 10–18 |
| cys2 | — | separate masked run: 12,16,20,24,28 configured | — | 12–28 step 2 |
| dayhoff6 | 9–21 step 2 | 6–18 | 10–18 step 2 | 8–18 |
| funcgroups8 | — | 7–14 | 9–13 step 2 | 7–14 |
| gbmr4 | — | 13–28 | 15–27 step 2 | 13–28 |
| gbmr7 | — | 11–35 | 13–35 step 2 | 13–35 |
| hp_kyte_doolittle2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 17–39 | 19–39 step 2 | 19–39 step 2 |
| hp_lehninger2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 15–30 | 17–29 step 2 | 17–29 step 2 |
| hp_lehninger_c_nonpolar2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 15–31 | 17–31 step 2 | 17–31 step 2 |
| hp_lehninger_hpc3 | — | 15–29 | 17–29 step 2 | 17–29 |
| hp_pbotc_1st_ed2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 17–30 | 17–29 step 2 | 17–29 step 2 |
| hp_pbotc_1st_ed_hpc3 | — | 15–31 | — | 17–31 |
| hp_thomas_dill2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 16–36 | 18–36 step 2 | 18–36 step 2 |
| hp_thomas_dill_no_c2 | 19, 21, 23, 25, 27, 29, 30, 31, 33, 35, 40 | 16–39 | 18–38 step 2 | 18–38 step 2 |
| hsdm17 | — | 4–10 | 7–9 step 2 | 5–10 |
| massspec18 | — | 4–9 | — | 5–9 |
| mmseqs12 | — | 5–10 | 6–10 | 6–10 |
| polarity4 | — | 9–25 | 13–25 step 2 | 11–25 |
| protein20 | 5–10 | 4–8 | 5–8 | 5–8 |
| sdm12 | — | 5–12 | 7–11 step 2 | 7–12 |
| uniprot18 | — | 4–9 | 5–9 | 5–9 |
| wass14 | — | 4–9 | 5–9 | 5–9 |
| wwmj5 | — | 7–15 | 9–15 step 2 | 9–15 |

Counts: QFO 79 pairs; SCOPe 300 pairs; time-split 123 pairs; revised shared grid 224 pairs. The QFO compatibility pilot used protein20 k5, dayhoff6 k9, and hp_thomas_dill2 k19/k30.

Time-split candidates contained 128 pairs. Its launch explicitly omitted funcgroups8 k7, gbmr4 k13, hsdm17 k5, polarity4 k11, and dayhoff6 k8. The held-out leaderboard uses one selected k per alphabet (19 pairs), which is a different purpose from the tuning sweep.

The cysteine-framework comparison has 168 configured pairs over ten alphabets, generally the corresponding expanded SCOPe ranges. These are configured ranges, not per-k completion claims. The historical separate SCOPe cys2 experiment specified k12,16,20,24,28 with masking. The revised shared grid now includes cys2 k12–28 step 2 for every experiment.

The revised grid uses the original SCOPe ranges anchored at protein20 k5–8, without the later below-minimum additions. The seven two-letter alphabets take step 2 beginning at their original minimum. Other alphabets take every integer. This is not a new calculation that makes every alphabet match protein20 exactly in chance-match probability.

![Shared alphabet and k-size list](shared-grid.png)

Canonical pairs: `data/kmerseek_benchmark_grid.tsv`. The generated `nextflow-runs/shared/benchmark-grid.config` supplies identical explicit pairs to SCOPe (`pairs`), QFO (`kmerseek_combos`) and the Swiss-Prot workflow (`kmerseek_alphabets`). Old results retain their original settings. Swiss-Prot and QFO launchers consume generated exports and check them against the source. SCOPe can load the generated config explicitly; its separate launch checkout has not been updated. No expanded run is claimed here.

Matching k-sizes alone does not match extension mode, mismatch penalties, masking, subsampling, query sets or score thresholds. SCOPe includes several penalty arms; QFO uses its extension setting. These must remain recorded alongside the shared grid.
