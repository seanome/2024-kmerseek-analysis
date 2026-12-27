# SCOPe40: kmerseek 0.6, 0.5, and Foldseek

```mermaid
flowchart LR
 A[SCOPe40 version 0.5 and 0.6 aggregate scores] --> C[Match 1696 settings and 5713 queries]
 B[Published Foldseek per-query results] --> D[Recover integer hits; use current database denominators]
 C --> E[Comparison tables and figures]
 D --> E
```

The leading kmerseek setting does not improve in 0.6. Both versions select sdm12, k=5, with the c_max extension penalty when selected by family sensitivity. Its family sensitivity AUC falls from 0.171344 to 0.169649. Foldseek remains much higher at 0.815519, using published search results with the denominator adjustment below.

![Version comparison](scope40_versions_foldseek.png)

Each panel uses the same 5,713 reference queries. A query's sensitivity is the fraction of its possible relatives ranked before the first hit to a different fold. The AUC integrates the sorted query sensitivities using the pipeline's trapezoidal rule. Higher is better. Missing hits score zero; ties count against kmerseek. AUC here is not conventional binary ROC AUC.

Family means same family. Superfamily means same superfamily but another family. Fold means same fold but another superfamily. Settings are selected by family score and carried unchanged across all three panels. Kmerseek uses sequence; Foldseek uses structure. No setting is selected separately for the superfamily or fold panel.

![All alphabet comparisons](scope40_versions_by_alphabet.png)

Panels run Fold, Superfamily, Family. Rows are sorted by the 0.6 fold score, highest first. Each row selects its best family-scoring setting independently in each version. Exact searches rank Jaccard scores; extended searches rank region_evalue. The same rule applies to both versions. `best_by_alphabet.tsv` records each selected k, extension setting, and score. These are benchmark-selected settings, not independent validation. The comparison uses the actual 0.5.0 results, including protein20; it does not silently substitute the later 0.5.1 protein20 repair.

## Matched settings

All 1,696 setting identities match between versions, across 23 alphabets. At family level, 169 improve, 673 worsen, and 854 are unchanged within 0.00000001. At superfamily level, 126 improve, 617 worsen, and 953 are unchanged. `matched_settings.tsv` contains every paired value. These counts describe measured differences, not statistical significance. E-value ranking is assessed here; statistical calibration is not.

## Foldseek provenance and limitations

The comparator is `data/tea_scope40_rocx_files/foldseek.rocx`, not an unverified recent rerun. Its 5,713 query identifiers match the reference list used by both kmerseek versions. Its database counts differ from the current 15,177-domain FASTA for 38 family, 252 superfamily, and 1,131 fold counts. Therefore this is not a fresh identical-database search comparison.

For every query, multiplying the published sensitivities by their original denominators recovers integer hit counts within 0.001. The original denominators are FAMCNT minus one, SFAMCNT minus FAMCNT plus one, and FOLDCNT minus SFAMCNT plus one. We then divide those recovered counts by the current database's possible relatives, excluding self and the closer hierarchical group. No additional Foldseek hits are inferred. The published sensitivities are retained in `foldseek_per_query.tsv.gz`; input hashes and count differences are in `sources.json`.

In `sources.json`, the 0.5.0 path is on the author's computer and the 0.6 path is on cluster scratch, so readers cannot open them. Use the SHA-256 hashes to check that a copy is the same file.

## Rebuild and checks

Run `python scripts/compare_scope40_versions.py` from a plotting environment with NumPy, matplotlib and seaborn. The committed compressed inputs are sufficient. To recollect them, run `scripts/collect_scope40_version_comparison.py --v050 <table> --v060 <table> --fasta <SCOPe40 FASTA>`.

The script checks every setting key, all query denominators, AUC bounds, tie bounds, and Foldseek integration against a separate arithmetic sum. The collector checks integer reconstruction and possible-positive bounds. The source 0.5.0 file hash matches the prior validated input; the 0.6 controller was job 55957590. No searches were rerun for this comparison. The 0.6 shuffled controls and per-query kmerseek sensitivity curves were not analysed here.

## All previous figures

The [figure collection](../dec16-figure-gallery/index.html) includes all saved PNG outputs from notebooks 277, 252 and 280, plus the related manuscript, calibration and midi-plus exports recovered for this comparison. The 55 image files include notebook displays and separately saved exports of some of the same panels. Historical images retain their original versions and scoring rules; they are not new 0.6 results.
