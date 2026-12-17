# QfO cross-species matrix

This workflow prepares one shared target-index set for each QfO proteome, then releases its 77 query pairs. Consumers use completed indexes read-only and cannot invoke index builds. A producer lock prevents another workflow from building the same target concurrently; separate directories hold each nested Nextflow session.

Each pair runs its settings one alphabet at a time. Searches with two-sided Pfam truth produce metrics and curves. Pairs missing query or target truth still search all settings and validate sequence identities and coordinates, but save null scores with an explicit missing-truth status. Metrics are never fabricated as zero. Every group saves validation and checksums before removing region and derived call intermediates. Indexes, metrics, curves, timings and validation records remain.

The controller requires the 79-setting pilot's PASS record, matching job ID, immutable image, complete setting list, unchanged retained outputs and completed cleanup. It then reads current traces and group-scratch quota, predicts memory, time and storage, and refuses a plan above node, time or storage limits. Small and large-output pairs have separate concurrency limits so large jobs cannot occupy every submission slot. Resources are estimates from measured history, not guaranteed bounds.

The smoke profile runs four pairs with two settings: mouse to human, mouse to P. nodorum, P. nodorum to mouse, and P. nodorum to human. Its purpose is to exercise shared-index production and both missing-truth directions and repeated consumption of the human indexes on Sherlock. The full mode requires all 6,006 directed pairs and 79 settings. Final aggregation rejects missing or duplicate pair receipts.

Four dependent controller waves partition the 78 target proteomes by FASTA size. Every target belongs to one wave, so its indexes are built once; the four waves cover all 6,006 pairs and 474,474 searches. Each controller has seven days. Wave summaries remain separate, and only the final controller can write the complete matrix summary. Resume refuses changed code, image, FASTA or Pfam truth. Queue delays or unexpectedly long tasks can still require a manual resume.

The smoke allocation must explicitly request at least 16 CPUs and 128 GB. Retention validation reads every precision–recall curve and verifies the combined curve table before deleting intermediates. Valid empty curves remain valid for zero-hit searches.

Written by Codex at Olga's request.
