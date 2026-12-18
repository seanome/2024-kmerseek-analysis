# SCOPe40 Walker A scoring

This offline scorer runs after the searches. It submits no jobs and does not assert that controls were run. It replaces the older 16-control plan for scoring purposes. Keep the input manifest, large tables and outputs on scratch. Use Python 3.11+ with NumPy, plus PyArrow for Parquet. Allow at least 8 GiB for one process. Run on a compute node for real data.

```bash
cd scripts/scope40-walker
python -B -m unittest -v
python walker.py /path/to/run.json /path/to/new-results
```

The output directory must be new. Only trust a successful exit with audit.json. Example private manifest fragment with placeholders follows. Paths resolve relative to the JSON.

```json
{
  "image": "sha256:<64 lowercase hex digits>",
  "inputs": {
    "domains": "scope_domains.tsv",
    "real": "scope40.fasta",
    "shuffled": "seed1.fasta",
    "alphabets": "classes.json"
  },
  "runs": [
    {
      "name": "massspec18.k4.exact", "arm": "real", "seed": 0,
      "version": "0.6.0", "image": "sha256:<same digest>",
      "path": "pairs/massspec18.k4.exact.pairs.parquet", "sha256": "<file hash>",
      "coverage": "coverage/exact.tsv", "coverage_sha256": "<file hash>"
    },
    {
      "name": "foldseek_tm", "arm": "real", "seed": 0,
      "version": "<actual comparator release>", "fix_names": true,
      "columns": ["query", "target", "qtmscore", "evalue"],
      "path": "foldseek_tm.tsv.gz", "sha256": "<file hash>",
      "coverage": "coverage/foldseek_tm.tsv", "coverage_sha256": "<file hash>"
    }
  ]
}
```

Supply the 31 SCOPe-settings.tsv names once for real and once for shuffled (seed 1), plus seven real comparator names in walker.TOOLS. Omit missing runs. Omit the shuffled FASTA only if there are no controls. Verify all hashes, executable versions, image, target index, calibration, prefilter limits and sequence provenance independently against scheduler records before preparing the manifest. The scorer verifies file hashes and declared version consistency. A manifest cannot independently prove provenance.

- Domains TSV has domain_id and scop_id (full family code). FASTA first tokens must match these IDs. Use the original sequences including chain separators. Alphabet JSON maps each of the 16 exclusive alphabet names to lists of uppercase residue groups covering the canonical amino acids, e.g. protein20 maps to the 20 individual letters. Use the verified 0.6.0 encodings. See the alphabet extraction in PR #230 scripts/scope40_ploop_shared_kmers.py.
- Each coverage TSV must independently document all 15,177 query IDs, with columns qid, status (complete), rows (raw row count including duplicates and self hits). Derive from verified successful batches, including zero-hit queries. A missing query fails validation.
- Parquet requires query_domain, target_domain and jaccard for exact or region_evalue for extension. TSV or TSV.gz uses query, target and the same scores, or bits for comparators except qtmscore for Foldseek-TM. Supply columns only for headerless files. Enable fix_names for raw structure names. Unexpected IDs abort. Use full lists, never sampled curves or prefiltered true pairs.

## Interpretation

metrics.tsv pools 344 queries. Historical scoring ranks nonfinite values last. The finite sensitivity drops them. False-first prefixes may split ties using truth. Whole-block prefixes use attainable score thresholds. Short lists have blank estimates and explicit terminal counts. Delta and ratio compare the same setting against its shuffle. curves.tsv samples historical false-first points for the 23 settings and tools, including exact budgets and list ends. The PS00017 point in audit.json uses the first historical match. motifs.tsv gives overlapping zero-based starts and flags canonical windows.

thresholds.tsv.gz uses ascending costs (negative for higher-is-better scores). Each available union TSV includes all directed pairs retained before the first different-fold hit, across the 16 settings and seven real comparators. Mask bit 0 is the first entry of each ordered audit dictionary. Finite masks identify support with a valid score. A partial arm never gets a union unless every required member is present. Original and actual use the first motif in real and arm-specific queries respectively, canonical uses all canonical matches. Targets remain real. Overlap is candidate evidence only. No coordinates from shuffled sequences should be mapped to native structures.

The audit is an intermediate result. It does not replace independent validation, historical version comparisons, eligible-query sensitivity analyses, trace attribution, a reviewed S2 handoff or publication. The source settings correspond to PR #249 selections.json at e7f1a4a3. Reconcile against any newer selections before use.

For an audited complete output, install Matplotlib and run `python plot.py /path/to/new-results` to render standalone SVG, PDF and PNG. Add `--historical /path/to/reference.tsv` for the two-panel comparison using a verified sampled 0.5.0 TSV with columns search (kmerseek.SETTING), different_fold_hits and true_pairs. The seven current comparators are used in both panels. Rendered curves are sampled for display. Use metrics.tsv for exact values. Inspect figures before publication.
