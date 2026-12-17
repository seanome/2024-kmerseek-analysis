# Run status

Submitted 2026-12-17 as Sherlock job **56184229**. The first scheduler check
showed **PENDING**; no training or search results exist yet.

Code: `200ed2b56692f1a034f97fa6854300024283d769`.
Launch directory: `$SCRATCH/pfam-clade-20261217/pilot-200ed2b5`.

- Requested experiment: 78 QFO proteomes, order/class/subphylum exclusions.
- First execution: 100 Pfam seed families, first 1,000 proteins from mouse, fruit fly,
  and E. coli; eight available exclusions plus three unfiltered query controls.
- Resource request: one Slurm allocation, four CPUs, 16 GB RAM, four-hour limit.
  No comparable training trace exists; the first run measures runtime and memory.
- Expected first usable artifact: taxonomy/build audit and raw pilot scores, within
  the four-hour allocation if the lookup and training steps succeed, plus queue time.
  This is a budget, not a measured completion forecast.
- Full benchmark: not submitted; scale only after measuring and checking the pilot.
- Swiss-Prot: order/class/subphylum configurations generated for the existing 13
  organisms. No search rerun submitted.

The transfer-node login rejected authentication. Public inputs will instead be
fetched inside the Slurm allocation from their pinned release/archive URLs, with
checksum checks. No change to authentication or shared infrastructure was made.
