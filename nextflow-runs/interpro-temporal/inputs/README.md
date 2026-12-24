# Local preparation for stages 01–03

Run from this directory with Python 3.10+ and the repository checkout containing `nextflow-runs/shared/decoys.py`. This is an offline preparation tool. No cluster or network access is performed. All output directories must be new. Discard partial directories after errors.

```bash
python -B -m unittest -v
python prepare.py verify runtime.lock.json "$FROZEN_LOCK_SHA256"
python prepare.py corpus t0.tsv corpus
mmseqs easy-cluster corpus/all.fa t0 tmp --min-seq-id 0.30 -c 0.80 --cov-mode 0 --cluster-mode 1 --threads 4
python prepare.py freeze t0.tsv frozen "$SWISSPROT_RELEASE" t0_cluster.tsv historical.sha256
python prepare.py normalize runtime.lock.json "$FROZEN_LOCK_SHA256" 108.0 development frozen/development.fa ips.jsonl receipt.json normalized
```

## Inputs and boundaries

* Obtain the expected lock SHA256 from an independently frozen receipt. See test_prepare.py for a synthetic schema only. The lock lists the raw versions index and manifests under files with SHA256 values relative to the lock. Pin tag 6.0.3.0, commit, observed JSON output_version, exact CLI applications and per-release members. Each member supplies the JSON library and version strings and SHA256 values for image, binary, command_template, masking, postprocess, models, thresholds, clans and mapping. Only the last four may differ. Verify official release contents, binary provenance, digest evidence and actual runtime settings separately. The verifier checks declared metadata and archived files. It cannot prove what ran.
* Use only the frozen reviewed t0 snapshot for t0.tsv with headers accession, taxid, sequence. Pin its public availability date, checksum, MMseqs2 version and parameters externally. Use identical inputs for both steps. The default alphabet admits the standard 20 residues. Extend with --alphabet only after verifying all engines. Historical input contains one lowercase canonical sequence SHA256 per line. Incomplete history leaves independence unknown. Keep the cohort.tsv selected flag when filtering. The reference contains every member of reference clusters. The pilot FASTAs contain up to 128 selected IDs per arm. IDs are full sequence hashes. Decoy IDs link to the biological split through decoys.jsonl. Cross-seed repeats are flagged for downstream content deduplication. Validate split similarity independently.
* The adapter follows [the tagged IPS6 JSON example](https://github.com/ebi-pf-team/interproscan6/blob/6.0.3.0/docs/output.md). Supply simple single-ID FASTA headers and a trusted, trace-derived receipt with release, split, fasta_sha256, jsonl_sha256, lock_sha256, matches_api false and applications mapping each enabled token to COMPLETED. Never construct that receipt from hits. Later test normalization requires --run-id and verified stage 05. Later reference normalization requires 110.0 and verified stage 06. List the runtime lock in stage 01 artifacts and include frozen_inputs with test_fasta_sha256 and reference_fasta_sha256 in the stage 02 receipt. Later decoys remain disabled. Require validated.json before consuming outputs. Missing JSONL records fail closed. Each calls.jsonl row includes zero-based half-open fragment unions and the original match and location fields, including integration and GO provenance where supplied. Coverage lists each protein and application separately.
* Before production, validate against real pilot output, reconcile TSV, independently audit task completion, compare unchanged Pfam runs, expand aliases, export typed Parquet tables and inventory models and release crosswalks. Check actual predictions on the storage system separately from the local receipt checks.
