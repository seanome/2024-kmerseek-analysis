# Offline evidence checks for stages 09–11

From this directory, run the standard-library tests and validate a normalized JSON input in a fresh output directory.

```sh
python3 -B -m unittest discover -s . -p 'test_temporal_audit.py'
python3 temporal_audit.py 09 clade.json clade-report
python3 temporal_audit.py 10 trials.json cost-report
python3 temporal_audit.py 11 counts.json paper-report
```

See the functions `lineage()`, `timing()` and `evidence()` in the tests for complete synthetic inputs. Empty tables have zero counts on stdout and no TSV. An empty TSV cell means missing. The command validates supplied data only. It cannot certify a stage receipt, launch work, or verify the provenance of self-reported fields. Keep raw data and identifiers private.

## 09

Supply one exclusion at a time. Use string NCBI IDs, an obsolete-to-current alias map, a query accession to sequence digest map, and pre-exclusion reference records with full ancestry including self. Mark ambiguous taxa unresolved. Provide actual cleaned IDs and the fingerprint recorded at index build time. The fingerprint is SHA256 of compact, ASCII-escaped JSON for sorted [ID, sequence digest] pairs. Audit settings and binary hashes separately. A missing family in the cleaned set is recorded as a loss. Compute shared reachable truth separately across all arms. This check does not retrain models or establish independence of their training data.

## 10

Use one frozen t0 protocol, environment and timing scope per input. Supply unique test sequence hashes mapped to lengths. For each parent allocation supply one record with globally distinct job ID, method from METHODS, 1-based replicate, normalized call digest, SHA256 of compact JSON for the sorted prefix of query hashes, pinned protocol digest, measured resource data, and scheduler status. No nested task rows. Supply numeric seconds or Slurm day-clock strings, aggregate process CPU separately from elapsed wall time, and scoped RSS in bytes, binary K/M/G/T or IEC units, or decimal KB/MB/GB/TB. Set verified_caps true only after checking hardware, worker limits, fresh outputs, offline lookup and scheduler evidence. Position is planned rotation. Verify actual order against logs.

For additive deployment costs use end-to-end transfers including alignment, with setup excluded. Supply optional increments keyed by n/IPS method/transfer method with the two corresponding call hashes and independently confirmed new instance IDs from stage 06 on that same prefix. Do not infer additions from hit totals. Summary ranges and medians use matched completed uncached allocations only. Fewer than three matched replicates indicate incomplete timing. Setup, historical agreement, separate trace reconciliation and full figures still require upstream evidence.

## 11

Supply recovery fractions only. Each row includes the existing results schema plus availability, numerator, denominator, eligible and recovered instance IDs and any additional scalar dimensions. Use null counts and value for unavailable endpoints. Precompute eligible IDs independently of method output. The audit rejects duplicate IDs and mismatched counts, retains collisions in the extended table only and hashes compact sorted JSON for each extended row before adding export flags. Join exported rows on experiment, tool, setting, query_set, target_db, stratum_axis, stratum_bin and metric. Optional matching_checks contain edges as a left ID to right IDs object and observed maximum cardinality. Use up to eight vertices per side. This oracle checks cardinality only. Interval estimation, source verification, Parquet typing and manuscript rendering are separate work.
