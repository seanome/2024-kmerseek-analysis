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
- Sherlock execution and final metric checks remain pending until the pilot completes. `validation.status` is written only after all three pairs pass.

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
