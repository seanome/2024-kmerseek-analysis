> Current status: [four full-run waves queued behind pilot and smoke validation](matrix-submission-20261217.md). Earlier sections retain their original pilot measurements.

# All QfO cross-species benchmark

The requested matrix contains 78 QfO proteomes and 6,006 directed query-target pairs. Both directions are included. Within-species pairs and the separately added Botryllus proteome are excluded.

`plan.py` records every pair, FASTA, annotation path and scoring availability. Nine human-query pairs have existing runs; the manifest identifies them but does not claim their results are complete or reusable. A missing annotation keeps the search pair in the plan and marks its score unavailable. Sherlock currently has annotations for 77 QfO proteomes: 5,852 pairs can be scored. The annotation builder records that P. nodorum has no entries in the pinned Pfam reference, leaving 154 pairs without truth on both sides.

## Bounded pilot

The pilot runs mouse to E. coli, E. coli to mouse, and mouse to human with protein20 k7 and dayhoff6 k11 in extension mode. It uses the full query proteome for each pair. Its purpose is to validate non-human query truth, human targets, result labels and cache provenance before expanding the matrix. Metapredict strata are disabled in this pilot; Pfam domain scoring and domain identity remain enabled.

The production pipeline accepts `--cross_species true --query_species <label>`. Cross-species mode rejects within-species targets and missing Pfam annotations. It supports the default workflow with kmerseek and Pfam scoring; human-specific alternative truth sets, baselines and MultiQC are disabled. Internal truth filenames retain their legacy names, but the truth summary and metric/curve rows identify the actual query species. Human divergence ages are not assigned to non-human pairs. Output directories are bound to SHA-256 hashes of query and target sequences and annotations.

`make -f scripts/qfo06-cross-species/Makefile pilot` rechecks live completed full-proteome traces before submission. Index and search tasks request 40 GB and 2 hours; scoring requests 96 GB and 3 hours. All tasks run inside one 16-CPU, 128-GB, four-hour Slurm allocation. Historical index/search observations cover these settings on mouse, chicken and E. coli targets; the largest measured peak was 10.8 GB and the longest task 23m 31s. Non-human scoring is not yet measured. This preflight does not size the full matrix.

The full matrix is **not launched by this PR**. Expansion requires a passing pilot, measured scoring resources, a search-only path for the 154 pairs without two-sided Pfam truth, and target-index scheduling that avoids concurrent writers. Reusing the existing human runs also requires completion and input/settings checks. Do not submit thousands of copies of the pilot or write shared indexes concurrently.

## Validation

- Existing QfO tests: 457 passed, one skipped.
- New tests: all 6,006 directed pairs are unique, no self pairs, reciprocal pairs present, Botryllus excluded, nine existing human pairs identified, and missing truth retained as unavailable.
- Synthetic annotations: mouse truth is selected while human annotations become the target map; absent query annotations fail.
- Cache checks using Nextflow 25.04.7's bundled runtime: unchanged inputs accepted, changed query rejected, unprovenanced nonempty directory rejected.
- Sherlock pilot 56178873 completed in 15m44s. Revalidation job 56195696 completed in 1m40s with validator version 2; all three pairs passed full region ID/coordinate and scoring-denominator checks. `validation.status` is written only after all three pairs pass.

Written by Codex at Olga's request.

## Sherlock submission, 2026-12-17

Pilot job `56174564` was submitted from source commit `10dca50ce2b1c591e1801bc11223fa6e419c3ea3`. Outputs go to `$SCRATCH/qfo06-cross-species-pilot-20261217`. Submission is not a completed validation.

The live input inventory confirmed 78 proteomes, 984,137 proteins declared in the registry, 6,006 directed pairs, zero self-species pairs, 5,852 pairs with both annotation files, and nine existing human-query pairs. FASTA presence was checked for every proteome; the registry protein total was not recounted from all FASTAs.

## Pilot startup repair

Job 56174564 failed before any task ran: the legacy nine-target list was checked against a list that already excluded the query species. A mouse query therefore failed while checking the default mouse target. The default list is now validated against the complete registry; the selected cross-species targets still exclude the query. A regression test executes the production selection block for mouse to E. coli, E. coli to mouse, mouse to human, all 77 other species, human defaults, and rejection of mouse to mouse.

## Sharing completed work across collaborators

A common directory alone does not deduplicate independent Nextflow sessions: task hashes include the session ID, and each local session database permits only one reader/writer. Resuming an existing run also needs its task metadata and work outputs. See [Nextflow cache and resume](https://docs.seqera.io/nextflow/cache-and-resume).

For this benchmark, share completed target indexes and annotation outputs while keeping each run's session cache and temporary work separate. A reusable index must be identified by target sequence checksum, container digest, alphabet, k, masking and all calibration/search-rule settings. One scheduled producer builds each missing entry; readers start only after validation and publication. Multiple workflows must not build the same storeDir entry concurrently. The full-matrix launcher still needs this producer/consumer scheduling before it can launch safely.

Collaborators need an agreed shared directory and Unix group access. No permissions or collaborator data were changed here. Use approved group scratch for active shared computation and retain durable copies on approved long-term storage; scratch purge still applies. Do not put intensive computation on group home merely to avoid scratch purge.

## Independent review and pilot validation, 2026-12-17

Two independent analysis reviews of the pilot covered the full change against base commit 4816052. Pilot review 1 found six issues: insufficient output validation, shared-index provenance, stale PASS markers, and three query-label errors. Commit dcc4c29 fixes all six. Pilot review 2 found two issues: exact-mode cache reuse after search filters change, and validation rejecting stored searches during resume. The second fixes bind search parameters and exact-mode index behavior to provenance, preserve daily traces before resume, and validate stored search evidence across those traces. The second fixes have not received another independent review.

The final local check passed 471 Python tests with one skip, both Groovy checks, shell syntax and whitespace checks. Negative fixtures reject corrupt regions, foreign accessions, invalid coordinates, partial query searches, missing metric combinations and missing execution evidence. A resume fixture accepts stored searches only when their original successful execution evidence remains, and rejects a failed current attempt.

Sherlock validation job 56195696 used 2.21 GiB peak RAM and checked 112,717,839 region rows across six searches. Every pair retained 156 metric rows. The query totals were 21,989 for mouse and 4,391 for E. coli. This validates the two-setting pilot; it does not validate the unbuilt full-run launcher or independently recompute the metric values.

Olga selected all 79 settings for all 6,006 pairs (474,474 searches before reuse) and authorized removing validated region intermediates after saving scores and validation records. Indexes and final results are retained. The full run is now queued behind successful pilot and smoke validation; see [current submission](matrix-submission-20261217.md).

## All-setting resource and retention check

The user selected all 79 settings and approved discarding validated regions. `settings79.json` enumerates the same settings found in completed searches of the current human-query run. `history-20261217.json` records 850 completed tasks from 11 traces. `size_full.py` recomputes the estimates from that snapshot; it stops on unresolved failed history or missing setting measurements.

The estimate scales each setting's largest observed runtime and output size by query FASTA bytes times target FASTA bytes. It projects 32,624 search-task hours (130,496 CPU-hours at four CPUs) and about 423 TB of retained regions for the full matrix. These are extrapolations, not bounds, and exclude indexing, scoring, validation and queue waits. They do not imply that the full run has been submitted.

A bounded mouse-to-human run tests all 79 settings and the retention path first. It projects 19.4 serial search hours and 251 GB of region Parquets, before compressed work files. At two concurrent searches, allow roughly 10–24 hours after allocation for search, scoring and validation; the batch requests 48 hours. Individual search asks are 128 GB and eight hours (measured maximum 57.8 GB; scaled runtime maximum 2.17 hours). Indexes request 96 GB and two hours; scoring requests 192 GB and 12 hours. The scoring request is deliberately provisional: existing measurements do not cover all large non-human scoring groups. A single 16-CPU, 384-GB hns allocation limits concurrency; local tasks can use 12 CPUs and 352 GB.

After all metrics and full region checks pass, the validator saves checksums of retained results. `discard_regions.py` verifies those checksums, records each region file's checksum and size, then removes only that run's region Parquets and compressed region CSVs. It retains indexes, timings, spectra, truth, calls, metrics, curves, logs and validation records. Changed retained outputs or foreign symlinks prevent deletion. Prepared records allow interrupted deletion to finish without requiring the searches again. The launcher refuses to restart a run whose cleanup was prepared; it must first be inspected using those records.

This expanded launch and cleanup code was added after the two independent review rounds. It has local regression tests but has not had a third independent review. The later matrix workflow implements shared-index scheduling and the missing-truth path; its separate two-round review and runtime gates are recorded in the [current submission](matrix-submission-20261217.md).


## Expanded submission, 2026-12-17

![QfO validation and submission status](qfo-validation-progress.png)

Sherlock preview job 56196901 completed successfully on source 0db101aa: 79 search settings, eight alphabet scoring groups, local executor, search concurrency two. Preview runs no searches. Expanded validation job **56196951** was then submitted from the same source with a 48-hour limit and was pending at the last check. Its directory is `$SCRATCH/qfo06-cross-species-79-pilot-20261217`. It has not yet passed runtime or retention validation. At that earlier check the full matrix was unsubmitted. It is now queued with dependencies; see the current submission below.

The expanded validator, retention and sizing suite passed 19 tests. In addition to the preceding review checks, it rejects changed scores and foreign region symlinks before deletion, preserves final metrics, and resumes prepared deletion after interruption. The later shared-index workflow and its conditional full submissions are recorded in [matrix-submission-20261217.md](matrix-submission-20261217.md).
