```mermaid
flowchart LR
 A["Ten range midpoints"] --> B["30 completed full searches"]
 B --> C["Queries finding toxin-labelled targets"]
 D["Same-reference phmmer"] --> C
```

# Preliminary RC1 toxin retrieval, 17 December 2026

At the midpoint of each requested k-size range, phmmer recovers a toxin-labelled
target for more queries than any of the ten kmerseek settings tested here.
This is a snapshot of ten settings, not the best k per alphabet or a verdict on
the complete 168-setting sweep. It measures thresholded retrieval, not top-N ranking.

![Toxin retrieval and other-target matches](swissprot_midpoint_retrieval.png)

Blue circles: queries with at least one target carrying Swiss-Prot's Toxin keyword.
Grey crosses: queries with at least one target without that keyword. A query may
count in both groups. Higher blue coverage means more queries recover a labelled
toxin; grey coverage is context, not a measured false-positive rate. Every row
uses all queries of that phylum, including queries shorter than k and those with
no reported hits. The first ten rows use kmerseek v0.6.0-rc1 region E-values;
the last uses phmmer full-sequence E-values. Their calibration can differ.

## Counts at E ≤1

Each cell is queries with at least one toxin-labelled hit / all queries.

| Method and setting | Arthropoda | Cnidaria | Mollusca |
|---|---:|---:|---:|
| hp_kyte_doolittle2 k28 | 0/1,231 | 6/235 | 2/3,655 |
| hp_lehninger2 k22 | 0/1,231 | 0/235 | 3/3,655 |
| hp_lehninger_c_nonpolar2 k23 | 0/1,231 | 1/235 | 3/3,655 |
| hp_lehninger_hpc3 k22 | 3/1,231 | 24/235 | 6/3,655 |
| hp_pbotc_1st_ed2 k23 | 0/1,231 | 3/235 | 4/3,655 |
| hp_pbotc_1st_ed_hpc3 k23 | 1/1,231 | 29/235 | 7/3,655 |
| hp_thomas_dill2 k26 | 0/1,231 | 17/235 | 3/3,655 |
| hp_thomas_dill_no_c2 k27 | 0/1,231 | 5/235 | 0/3,655 |
| aro_hyd_arg_chg_pol5 k12 | 1/1,231 | 7/235 | 3/3,655 |
| aro_hyd_chg_pol4 k13 | 1/1,231 | 18/235 | 5/3,655 |
| phmmer | 416/1,231 | 61/235 | 866/3,655 |

## Counts at E ≤10

The lower panels show the same threshold. Relaxing E does not close the gap here.

| Method and setting | Arthropoda | Cnidaria | Mollusca |
|---|---:|---:|---:|
| hp_kyte_doolittle2 k28 | 0/1,231 | 16/235 | 16/3,655 |
| hp_lehninger2 k22 | 1/1,231 | 16/235 | 3/3,655 |
| hp_lehninger_c_nonpolar2 k23 | 2/1,231 | 14/235 | 5/3,655 |
| hp_lehninger_hpc3 k22 | 3/1,231 | 24/235 | 6/3,655 |
| hp_pbotc_1st_ed2 k23 | 1/1,231 | 24/235 | 7/3,655 |
| hp_pbotc_1st_ed_hpc3 k23 | 1/1,231 | 29/235 | 7/3,655 |
| hp_thomas_dill2 k26 | 5/1,231 | 26/235 | 6/3,655 |
| hp_thomas_dill_no_c2 k27 | 0/1,231 | 17/235 | 5/3,655 |
| aro_hyd_arg_chg_pol5 k12 | 2/1,231 | 13/235 | 13/3,655 |
| aro_hyd_chg_pol4 k13 | 2/1,231 | 24/235 | 19/3,655 |
| phmmer | 695/1,231 | 72/235 | 1,408/3,655 |

## Interpretation and limits

Cnidaria has the largest kmerseek recovery fraction here. Pbotc HPC3 k23 recovers
a labelled toxin for 29/235 queries (12.3%) at E ≤1; phmmer does so for 61/235
(26.0%). That kmerseek setting also matches targets without the toxin keyword for
70/235 queries at the same threshold. Do not treat all returned matches as toxin
homologs.

Short queries matter: 1,312 of 3,655 Mollusca queries are shorter than k23 and
cannot seed that setting. They remain in the denominator because the experiment
asks about recovery of the full query set. The CSV also reports length-eligible
counts for every setting; this snapshot does not adjust or optimize k by query.

A concrete reported match is Cnidaria query `sp:P0DN09` to the tick protein
`Q9GP15`, Kunitz-type anticoagulant Ir-CPI, at region E = 7.268286409552832e-8
with Pbotc HPC3 k23. This is a sequence match and toxin-keyword retrieval, not a
new experimental functional annotation.

The midpoints were chosen before inspecting outcomes as floor((min k + max k)/2).
All 30 files were complete; unfinished settings are not counted as zero. All
finite, nonnegative region E-values are eligible. Infinite/NaN values do not pass
a threshold. A query counts once regardless of duplicate regions or targets.
These thresholds do not test E-value calibration, family-specific homology,
precision, recall against all homologs, or the top-10 ranking used in notebook 365.
The old Poisson-ranked cys2 conclusion is not used as a comparator.

## Reproduction and validation

- Source: `$SCRATCH/cys-rc1-20261217/ten-alphabets`, full Swiss-Prot references with
  the query phylum held out; all 1,231 Arthropoda, 235 Cnidaria and 3,655 Mollusca queries.
- kmerseek RC1 source: `7fc717401f1b08f7454641ded436677ac0b9efb8`.
- Summary: `scripts/summarize_cys_rc1_preliminary.py`, analysis commit `0dcfa70c`.
  Job 56207702 requested 8 CPUs, 32 GB and one hour. It completed in 1m19s, exit 0.
  Slurm reported 20,390,460 KB peak RSS; `/usr/bin/time` reported 8,903,836 KB. A later edit corrects the progress-log label
  from E≤1 to E≤10; the saved threshold-specific tables were already correct.
- Figure: `scripts/plot_cys_rc1_preliminary.py`, repository `pubfig` and Nature style.
- `provenance.json` records file sizes, modification times, run path and query-table
  checksum. Each input's size and modification time were checked before/after reading.
- Two tests cover duplicate regions, infinite/NaN scores, toxin labels, empty files
  and the phmmer E-value column. An independent standard-library CSV scan reproduced
  Cnidaria Pbotc HPC3 k23: 29 toxin/70 other-query matches at E≤1 and 29/71 at E≤10.
- Summary tables were cross-checked against the stored per-query minima and the
  original query denominators. No raw multi-GB hit files were copied to the laptop.

[All counts, including E≤0.01 and length eligibility](swissprot_midpoint_summary.csv)
· [Per-query minima](swissprot_midpoint_per_query.parquet)
· [Input provenance](provenance.json)
