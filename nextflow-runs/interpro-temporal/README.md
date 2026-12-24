# Retrospective InterPro benchmark

Local preparation, scoring and audit commands for a paired 108.0 → 110.0 comparison. Use a single InterProScan 6 implementation across databases, with 109.0 optional. Verify official support for both endpoints and the candidate tag 6.0.3.0 before generating a lock. Do not mix legacy calls or cached matches into the comparison.

From this directory on Unix with Python 3.12 run

    make test
    make doctor
    make stage-00 RUN_ID=pilot1 MODE=plan
    make stage-00 RUN_ID=pilot1 MODE=guard

These commands do not launch searches. Use make verify-stage STAGE=05 RUN_ID=pilot1 to check a completed prerequisite. make verify-all is deliberately strict and requires every stage, including extensions. For an inventory including missing entries run python3 ops/control.py verify-all. Never create passing receipts from test fixtures.

## Execution order

| Stage | Command or module | Required evidence |
|---|---|---|
| 00 | [ops/control.py](ops/README.md) | Inventory and privately reconcile active, failed and reusable jobs before reserving any work |
| 01–03 | [inputs/prepare.py](inputs/README.md) | Archived release manifests, identical implementation, t0 reviewed sequences and historical exclusions, MMseqs clusters, successful per-application scans |
| 04–06 | [scoring/evaluate.py and compare.py](scoring/README.md) | Frozen ID crosswalk, pre-annotation rankings and projected calls, t0-only calibration, locked predictions before later test joins |
| 07–08 | [endpoints/secondary.py](endpoints/README.md) | Complete later reference membership for new entries or independent dated GO evidence |
| 09–11 | [audit/temporal_audit.py](audit/README.md) | Exclusion lineages, matched cost trials and independent count tables |

The primary estimand is the difference in recall of gained Pfam Domain locations between Kmerseek 0.6.0 sdm12 k5 c_max and MMseqs2. Require a stable pre-existing Domain accession at both releases, no t0 Pfam overlap and ≥80% reciprocal residue overlap with one prediction. The denominator includes abstentions. Report all projected additions on the same proteins when estimating confirmation. Compare unchanged proteins first and repeat on all frozen t0 sequences. This measures agreement with later annotation, not independent experimental truth.

For each method, select the most permissive inclusive score threshold yielding at most one new projected Domain instance per 100 valid development seed-1 decoys. Keep real and shuffled t0 annotations separate. Use the split name dev for development rows in the calibration CLI. Score seeds 2 and 3 separately. Lock the prediction tables and rankings before unblinding. Do not select methods by test gains.

## Boundaries and reuse

Reuse nextflow-runs/shared/decoys.py and validate previous work in #237, #239, #245, #246 and #247 before scheduling. The compact transfers in #237 lose unlabeled neighbors. Use raw search rows as described in #252. For scoring, map normalized signature_id to acc through the frozen crosswalk and intervals to fragments. Collapse exact duplicates by query, accession and merged intervals, retaining source IDs. Keep explicit empty lists from validated coverage. Trust only verified job receipts and full query inventories.

This directory provides offline components. It does not supply the historical archives, validate the live compatibility service, submit Slurm jobs, implement full raw-to-manuscript orchestration or certify biological results. The modules accept normalized inputs, with synthetic examples in the tests. No source data, personal paths or scheduler credentials belong in this directory.
