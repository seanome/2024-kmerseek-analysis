# Shared grid preparation

The new cross-species runs use the 224-pair, 24-alphabet grid in
`data/kmerseek_benchmark_grid.tsv`, shared with PR 246. Protein uses k5–8;
SCOPe base ranges apply to other alphabets, with step 2 for the seven two-letter
alphabets. `scripts/benchmark_grid.py` exports the JSON and shared Nextflow config.
The expanded launcher refuses stale exports.

The full-matrix gate requires validation of all 224 pairs and measurements for every
requested pair. The previous 79-setting pilot cannot satisfy that gate. New alphabets
without a measured optimal mismatch penalty use fixed C=2; measured penalties remain
unchanged. The four new encodings are accepted by the QFO workflow.

No expanded pilot or full matrix has been submitted from this branch. The 384 GB,
48-hour pilot request is inherited from the earlier launcher and still needs checking
against measurements for the new settings before submission. Historical jobs and
results remain unchanged. SCOPe, time-split, toxins and cysteine use the shared launch adapter documented in docs/shared_benchmark_grid.md.

Validation: 34 existing QFO tests passed; shell syntax and whitespace checks passed.
Both worktrees contain identical 224-pair exports. A deliberately changed protein k
caused the export check to refuse the stale file. No full new-grid Nextflow run was tested.
