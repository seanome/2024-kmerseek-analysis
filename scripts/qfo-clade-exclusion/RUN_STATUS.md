# Run status

Prepared 2026-12-17. The Pfam compatibility pilot has not yet been submitted.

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
