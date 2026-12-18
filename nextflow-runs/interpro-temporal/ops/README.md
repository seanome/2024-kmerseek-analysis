# Offline checks and private scheduling ledger

Run from nextflow-runs/interpro-temporal on a Unix host with Python 3.12.
These commands neither launch jobs nor access Sherlock.

```sh
python3 -B -m unittest discover -s ops -v
python3 -B ops/control.py doctor
python3 -B ops/control.py plan 01 --run-id pilot1
python3 -B ops/control.py guard 01 --run-id pilot1
python3 -B ops/control.py verify-stage 00 --run-id pilot1 --require-pass
python3 -B ops/control.py verify-all
```

The guard checks prerequisite receipts recursively and refuses to repeat a completed
or excluded stage. Stage 00 has no prerequisite. The guard alone never authorizes
submission. The coordinator must still check live scheduler state, code provenance,
locks, resources, arm-specific eligibility and the actual outputs.

## Receipt protocol

Copy example.json into docs/interpro-temporal/receipts/NN.json at the repository
root only after replacing the example fields. Bind the exact source commit used
before recording the receipt. Use a single run ID per receipt chain. Archive
superseded chains in Git before replacing them. Use the exact byte SHA256 of the
direct parent's JSON keyed by its stage in prerequisites. Stage 09 depends on 01,
stages 07, 08, 10 and 11 depend on 06. Stages 01 through 06 depend on their
immediate predecessor. Recheck additional optional inputs via artifacts.

Use a map from repository-relative file names to lowercase SHA256 in artifacts.
Include frozen protocol and lock files and compact evidence manifests with
logical IDs and hashes for large external files. Keep private mappings off Git.
Exclude mutable STATE.md and receipts. For each passing arm, proof maps the arm
name to a listed artifact. Set evidence to real only after reviewing real data.
Use integer counts including zero, with explicit completion evidence for empty
batches. Record test outcomes, commands, versions, costs, exclusions, job IDs
and a resume command. No private paths, credentials or account names.

PASS needs all required arms to pass. PARTIAL needs a verified subset and
documented gaps. BLOCKED and NOT_APPLICABLE require reasons and no passing
arms. Missing optional arms can be reported separately. verify-all lists absent
receipts as MISSING and fails for invalid receipts. Add --require-pass to reject
missing and nonpassing stages too. Verification checks declarations and local
hashes. It cannot establish the truth of a declaration, inspect remote files,
validate scientific choices, or certify a real run by itself.

## Coordinator procedure

Use one private 0700 directory outside all worktrees on one coordinator host
with reliable flock and durable atomic rename. Use the same absolute ledger
path across tracks and retries. Never delete the ledger to clear capacity.
Hash a canonical, sorted JSON object with input, protocol, executable, settings
and arm digests, excluding paths, into UNIT. Reconcile manifests, squeue and
sacct first. Use proof strings that identify actual private audit records.

```sh
python3 ops/control.py ledger "$BOOK" reserve "$UNIT" --slots 5 --limit 16 --proof "$AUDIT"
# Read the JSON string token. Use it as the Slurm job name for reconciliation.
python3 ops/control.py ledger "$BOOK" bind "$TOKEN" --job "$JOB" --session "$SESSION" --workdir "$WORK" --proof "$SUBMISSION"
python3 ops/control.py ledger "$BOOK" show "$TOKEN"
python3 ops/control.py ledger "$BOOK" verified "$TOKEN" --proof "$VALIDATION"
```

Reserve the peak total tasks including controllers, child tasks and pilots.
Always use the same lower site limit where applicable. Configure actual array,
queue and per-process limits accordingly. Serialize if uncertain. Bind the
numeric job ID immediately after submission. A lost response leaves the
intent charged. Look up its token before retrying. If a live job has no local
intent, use adopt with UNIT, --slots and the bind options to record it without
submitting. Unknown state blocks launches. Only mark failed with --proof
after confirming no live job remains. A retry gets a fresh token. Only mark
verified after checking exit status, declared hashes and complete query coverage.
A verified unit cannot be reserved again. Investigate stale data separately.
