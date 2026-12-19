# Kmerseek 0.6 midi-plus pilot validation

Checked on Sherlock on December 15, 2026. Controller job: 55953111.

```mermaid
flowchart LR
 A[998 human queries and two QfO target proteomes] --> B[Four settings per target, extended search]
 B --> C[Eight validated search files]
 C --> D[Pfam transfer scoring and comparison with 0.5]
```

The recorded workflow and table checks passed: all 36 workflow tasks completed, with zero failed or ignored tasks. Controller 55953111 exited 0 after 40 minutes 52 seconds. The final aggregate matched all 16 independently checked per-setting Fmax and truth-count values. This is a technical pilot check, not a calibration study or a full benchmark result.

## Search checks

- All eight expected species/setting files are present and nonempty: protein20 k5, dayhoff6 k9, and hp_thomas_dill2 k19 and k30, each against mouse and zebrafish.
- All 121,832,581 region rows use `pr_same_from=region-length-scaled` and report 998 queries. An independent FASTA header count also gives 998.
- Every E-value source is `ka` or `run_step`; none is the older `run` label. Rows were counted with a parquet parser, not by splitting CSV text on commas.
- The current trace uses the Python-containing `0.6.0-rc1-py` image. Search logs identify indexes built by kmerseek 0.6.0.
- The 0.5 and 0.6 human truth tables contain the same 2,435 records. The mouse and zebrafish domain maps also contain identical sorted records: 49,998 and 28,019. Parquet byte hashes differ; logical records agree.

## Comparison with 0.5

![Matched QfO pilot Fmax comparison](midi-plus-pilot-fmax.png)

Fmax is the best balance of precision and recall over score thresholds; higher is better. The figure shows overall Pfam domain scores with repeated transfers merged (`dedup_transfers=true`), projected intervals, and the same truth set. The CSV includes all 16 comparisons, with and without merging repeated transfers. Both plots use the same horizontal scale. Points are offset vertically to keep equal values visible.

The protein20 k5 score rises from 0.417643 to 0.882691 for mouse and from 0.107020 to 0.554394 for zebrafish. Other plotted differences are at most 0.0000014 in absolute Fmax. The protein20 search logs show no stored calibration fit in 0.5 and a fit in 0.6, with the same extension penalty and give-up margin in the checked mouse tasks. That observation does not isolate the cause of the score change.

This evaluator ranks on `region_enrichment` and applies a corrected region-tail-probability filter. It does not rank on `region_evalue`. These scores therefore do not by themselves establish E-value calibration. The Swiss-Prot truth set is absent in both pilots; this comparison covers Pfam only.

## What the protein20 logs show, December 19

The mouse protein20 k5 index and search logs from the two pilots differ in one step, the Karlin-Altschul fit:

| Pilot | Index log | Search log |
|---|---|---|
| 0.5 | match probability 0.000; 3,699,987 regions and 2,649,029 chance regions, "too few to fit; nothing stored" | "no fit ... regions are extended but not chained ... region_evalue is region_run_evalue" |
| 0.6 | `Pr(same class) from: region-length-scaled`, match probability 0.059; fit stored: r_database 0.916, K 0.0002, rms 0.022 | "K 0.0002, r_database 0.916 (stored in the index ...)" |

With no fit, 0.5 left every protein20 region unchained. With the fit, 0.6 chains them. That would change the calls even though the evaluator ranks on `region_enrichment`, not on `region_evalue`. The 0.6 search files agree with this: 98.5% of mouse and 98.7% of zebrafish protein20 regions have a Karlin-Altschul E-value (4,214,744 of 4,277,312 and 4,335,682 of 4,394,826). The other three settings had a fit in both versions, and their Fmax changes by at most 0.0000014.

These logs show that 0.6 gets a fit for protein20 where 0.5 did not. They do not show whether the `region-length-scaled` rule or another 0.6 change is what made the fit possible. Settling that takes one 0.6 protein20 index built with `--pr-same-from region`.

## Sources and reproduction

- Running code: PR 239, commit `b3a0b83d26734de22830f30b5429e3488a9af910`.
- Launch directory: `$SCRATCH/2024-kmerseek-analysis-midi06/nextflow-runs/qfo-pfam-region-benchmark/run-midi-plus-0.6-extend-pilot`.
- Output directories: `$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/midi-plus/results-0.5-extend-pilot` and `results-0.6-extend-pilot`.
- Search record: `midi-plus-search-validation.json`.
- Truth and metric record: `midi-plus-truth-and-metrics-validation.json`.
- All comparisons: `midi-plus-0.5-vs-0.6.csv`.
- Scientific cause of the protein20 change and null-query E-value calibration remain untested.

## Follow-up launches

After this pilot passed, SCOPe40 full benchmark job 55957590 and time-split pilot job 55957595 were submitted on December 15. These are launch records, not completed benchmark results.

SCOPe40 uses 600 measured process/setting resource rows from prior traces and max_forks=200. Time-split refreshes 246 search measurements at launch and uses a separate launch-pilot-kmerseek0.6 directory. Both pipelines passed compute-node stub checks after correcting deferred index output-name evaluation; time-split passed all 23 stub tasks.

The committed helpers compare truth records and reported query counts; they do not compare the old and new staged query or target FASTA contents. Sequence identity between runs remains unverified. Reproducing that comparison requires content hashes of both runs’ staged FASTA inputs. These tables describe the two recorded runs, without establishing identical sequence inputs.

## Query-input follow-up, December 17

The checked mouse protein20 tasks from both versions point to the same query FASTA. Both staged paths now hash to `04965fb6a2b0f578dbe2c31dc97a5de4f27c5bc990286fd01858eb0ebdb053a7`, with 998 records and 689,021 bytes. The shared file's modification and change times are December 3, before either pilot. This supports a common query input for those tasks. It is not an immutable digest captured at execution time or an audit of every task. The original query-identity limitation above is narrowed by this evidence, not removed. See `query-input-evidence.json` for paths and checks.
