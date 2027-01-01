# Shared-index matrix submission, 2026-12-17

![Queued prerequisites and dependent waves](qfo-validation-progress.png)

Source ec47215a is pinned in the Sherlock matrix checkout. No full-matrix searches have started. The 79-setting pilot (56196951) and corrected four-pair smoke test (56207291) were pending at the 13:20 Pacific scheduler check.

| Wave | Job | Required successful jobs |
|---|---|---|
| 0 | 56207502 | 56196951 and 56207291 |
| 1 | 56207505 | 56207502 |
| 2 | 56207511 | 56207505 |
| 3 | 56207514 | 56207511 |

All controllers request two CPUs, 8 GB and seven days on normal with QOS long. The first normal submission without QOS long was rejected before any job was created. A failed prerequisite cancels dependent jobs. Output root: `$GROUP_SCRATCH/qfo06-cross-species-79-full-20261217`. The four disjoint target groups cover 6,006 pairs and 474,474 searches. Each controller remeasures task requests and storage from traces and the passed pilot. The model projects 32,624 search-task hours before indexing, scoring, validation or queue waits. Four waves avoid relying on one seven-day controller; long queue delays can still require manual resume.

One producer builds each target's settings. Consumers verify the completed index manifest and open indexes read-only. The 154 pairs involving P. nodorum, whose pinned reference has no Pfam truth, run searches and save explicit null scores. No accuracy can be calculated for these pairs. Full-run cleanup removes region and derived call intermediates only after metrics, readable curves, sequence/coordinate checks and retained-file hashes pass.

Smoke 56206237 built three target index sets in 39–65 seconds each (2.9–4.4 GB peak RSS), then failed on generated Nextflow configuration compilation before any search. The same failure was reproduced with Nextflow 25.04.7's parser locally; emitting multiline configuration fixed both producer and consumer configurations. Corrected smoke 56207291 requests 16 CPUs, 128 GB and four hours. Its runtime outcome is not yet known.

These two matrix reviews came after the two pilot reviews described in the [README](README.md).

| Matrix review | Findings | Fixed | Not changed | Commit |
|---|---:|---:|---:|---|
| 1 | 5 | 5 | 0 | cd1be674 |
| 2 | 2 | 2 | 0 | ec47215a |

The fixes after matrix review 1 covered closure scope, qualified process names, empty resumed traces, retained-truth storage estimates and deleted-region sizing. The fixes after matrix review 2 required complete readable curves before cleanup and guarded the smoke allocation. Its separate controller-duration concern led to four waves. Both reviews were independent analysis reviews; fixes after matrix review 2 have not had another independent review.

Checks: 490 Python tests passed and one skipped before the final parser regression was added; all 34 matrix/validation tests passed afterward, including the new parser test. Shell syntax and whitespace checks passed. Tests reject missing/corrupt curves, changed annotations, incomplete read-only indexes, and incomplete or duplicate matrix receipts. Four-wave coverage independently totals 6,006 distinct pairs, 154 missing-truth pairs and 474,474 searches. Full runtime and cleanup remain gated by queued jobs.

Written by Codex at Olga's request.
