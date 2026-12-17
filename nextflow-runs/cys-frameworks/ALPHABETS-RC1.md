```mermaid
flowchart LR
  A[Ten alphabets: 168 settings] --> B[RC1: three held-out phyla]
  B --> C[504 searches in 180 jobs]
```

![Full alphabet run](alphabet-run.png)

Run every integer k-size in Olga's requested ranges on kmerseek v0.6.0-rc1.
The reviewable manifest is `tables/cys_frameworks/settings_ten_alphabets_rc1.csv`.
The run uses all queries and the full references for Arthropoda, Cnidaria and
Mollusca. There is no sampling, cys2 setting, or skipped k-size in this run.
The separate cys2 run remains a separate experiment.

`prepare_cys_alphabets_rc1.py` reads the alphabet pilot traces at launch. It
writes settings, per-setting estimates, grouped resource requests and trace
checksums into a fresh launch directory. Each job runs at most four consecutive
k-sizes. RC1 source identity and all alphabet names are checked inside the head
allocation. A Nextflow stub run must produce exactly the expected 504 filenames
before real tasks can start.

First requests are 55–299 GB, 8 CPUs, and 3–20 hours per group. Two-letter
alphabets borrow Thomas–Dill measurements, three-letter alphabets borrow the
Pbotc three-letter pilot, and the four/five-letter alphabets borrow gbmr4.
Seven alphabets have no measurements of their own. These are composition-sensitive
estimates, not established upper bounds. The index estimate scales peak memory
by 25 for full reference residues; searches use the observed up-to-50-fold memory
growth. Both add 30 percent. Below the smallest measured k, the estimate doubles
per removed position for a two-letter alphabet. Runtime uses 25-fold reference
scaling plus a four-fold RC1 fit allowance; searches use a 500-fold pilot runtime
allowance from the earlier full-query runs. Successful retries supersede earlier
pilot failures; unresolved failures block preparation. No request exceeds 500 GB
or 20 hours. The 180 groups include 18 bigmem jobs; grouping keeps short settings
together and releases resources after each group.

The prior gbmr4 k8 search failed at 4 GB and completed at 8 GB, peaking at 4.1 GB.
Its full-reference estimate is 267 GB. Earlier cys2 index failures at 700 GB were
fixed by streamed fit counting in a prior kmerseek version; RC1 full cys2 indexes
have completed at 32 GB. These older failed fits do not size the new alphabet run.

Launch on Sherlock, from an isolated copy of this commit:

```bash
bash scripts/cys-rc1/launch-alphabets.sh "$SCRATCH/cys-rc1-20261217/ten-alphabets"
```

The head has 2 CPUs, 8 GB and a two-day limit. Search output is published when its
group completes; initial groups are expected within hours after scheduling, but
whole-run completion depends on cluster availability. Original hit CSVs retain
Poisson diagnostics; downstream reduction ranks by region E-value.

Submitted 2026-12-17 as Slurm head job **56172230**, from commit `e037c29b`.
Launch directory: `$SCRATCH/cys-rc1-20261217/ten-alphabets`.
Source snapshot: `$SCRATCH/2024-kmerseek-analysis-alphabets-rc1-e037c29b`.
The deployed manifest was read back: all ten names and inclusive ranges match,
with 168 unique settings. The head is running and has submitted all three full-reference preparation tasks.
Local validation: 14 tests passed, Black passed, and shell syntax checks passed.
The RC1 source and alphabet checks passed inside the head allocation. The
compute-node stub run completed all 192 tasks and produced exactly the expected
504 filenames. The real Slurm workflow started afterward; searches had not yet
started at this check.

The first alphabet head subsequently failed after 10m40s: Slurm refused a
submission with `QOSMaxSubmitJobPerUserLimit`. This was a submission rejection,
not an out-of-memory failure. Nextflow cancelled the remaining tasks. Two
completed batches produced empty hit CSVs. Limit this workflow to 20 outstanding
Slurm tasks (previously 200); other workflows share the account limit. Resume
with `NF_RESUME=1` to reuse completed work. The first trace and exit status are
preserved before resuming. The completed batches peaked at 3.6 and 4.6 GB, below
their 55 and 72 GB requests, so this repair changes concurrency, not task memory.

Resubmitted as **56173306** with `NF_RESUME=1`, from repair commit `6504c70b`.
Nextflow 25.04.7 resolved `executor.queueSize = 20` on Sherlock. All 15 local
tests and all four actual-launcher tests on Sherlock passed. The fresh
resource preparation matched the original settings and per-task resources
exactly before the repaired configuration was installed.
