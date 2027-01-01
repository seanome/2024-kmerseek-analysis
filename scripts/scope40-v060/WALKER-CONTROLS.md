# Plan the Walker A shuffled controls

The historical prepare_controls.sh covers 16 settings. The curve panel uses 23, including eight of those 16. Use this standalone planner for their union. Neither step launches a search.

    python3 -B -m unittest discover -s scripts/tests -p test_plan_walker_controls.py
    python3 scripts/scope40-v060/plan_walker_controls.py /private/path/inventory.json
    python3 scripts/scope40-v060/plan_walker_controls.py /private/path/pending.txt --inventory /private/path/inventory.json

Use Python 3.11+. Fill the private inventory only after checking live jobs, archived receipts, actual effective parameters, index metadata, identical real targets, shuffled FASTA and version. Supply lowercase SHA256 values without prefixes for image, real_target, shuffled_fasta and each index manifest. For each row record the audit evidence location in audit. Mark missing only after excluding equivalent completed or active work. For running rows add job (numeric Slurm ID). For verified rows add path, sha256 and completed_queries from independent coverage evidence. File paths resolve from the inventory directory. Leave unresolved rows unknown or stale. The planner refuses unresolved inventories. It trusts the coordinator's audit of the stated provenance and checks the hashes of verified result files. Never commit private receipts.

If the pending file is empty, stop. Otherwise inspect the PR #238 Make target run-v060-controls-shuffled-sbatch using make -n and the absolute pending file as V050_CTRL_LIST, SHUFFLE_K=2 and SHUFFLE_SEED=1. Until PR #238 merges, that target exists only on its branch, olgabot/scope40-kmerseek-0.6. Check out that branch and run make -n in its nextflow-runs/scope40-alphabet-ksize-v040 folder. Reconcile the final job list immediately before any separately authorized submission. Confirm isolated outputs, real calibrated indexes, exact-mode penalty zero, published pairs, allocation and aggregate concurrency limits. Use #251 for offline scoring after the data return. The archived figures and validator remain historical.
