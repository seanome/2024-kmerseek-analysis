# Temporal Pfam Domain evaluation core

Run `python -B -m unittest -v` from this directory with Python 3.10 or later. Only live sequence alignment requires Biopython 1.85. For each command use `python evaluate.py COMMAND < request.json`. The JSON object contains the named arguments below. See test_core.py for small fixtures.

A call is e.g. `{"id":"e1","acc":"PF00001","fragments":[[3,7],[10,13]]}`. Use unique evidence IDs within each query and side. Coordinates are zero-based and half-open. Normalize accession versions and isolate Pfam upstream.

1. **rank** takes rows for one query and mode (region_evalue, bits or jaccard). Each raw row needs id, target, coordinates (integer array), identical (boolean comparing sequence digests), the numeric field named by mode and evalue for bits. Keep all hits before annotation joins. Output strength is negative region E-value or positive bits/Jaccard. Keep each method separate.
2. **transfer** takes ranked (rank output), query (sequence), targets (ID to object containing sequence and calls, including empty arrays). Uses only rank one. Local alignment uses target first, first optimal traceback, BLOSUM62 and affine cost 11 + length − 1. Requires at least half of instance residues mapped.
3. **additions** takes old (all t0 query Pfam calls), predicted (transfer calls), domains (t0 Domain accession list). Use each decoy's own scanned annotations. Persist all additions before reading t1.
4. **tune** takes rows containing query, split "dev", seed 0 for real or 1 for shuffled, complete true, strength (null for no hit) and calls (additions). Include all valid jobs. Freeze the most permissive inclusive threshold yielding at most one addition per 100 decoys. **apply** takes row (strength, calls) and cutoff from tune.
5. **delta** takes old, new and stable_domains (independently curated unambiguous unchanged Domain IDs at both releases). Raw gain/loss labels describe geometric changes only. Use only eligible rows as gains. Duplicate or split evidence requires upstream provenance review.
6. **score** takes rows with query, cluster, gains and calls (apply output, including later retired IDs). Include every eligible query even if both lists are empty. Optional threshold for delta and score is reciprocal overlap in percent, default 80. **contrast** replaces calls with left and right call arrays to estimate left minus right recall with paired cluster and accession resampling. Intervals with fewer than 20 contributing blocks are descriptive.

These functions trust the caller to enforce manifest completeness, release locks, crosswalk validation, blind partitions and prediction receipts. This is the primary A calculation only. It does not run searches, verify sealed inputs, select secondary settings, evaluate integrated entries or generate publication tables.

## Paired evaluation after unblinding

Run python3 compare.py compare with JSON on stdin. See test_compare.py. clusters maps each frozen query ID to a cluster. old, new, left and right map every ID to a call list, including explicit empty lists. Supply complete Pfam calls at both dates and thresholded t0 projections from fixed sdm12 k5 c_max (left) and MMseqs2 (right). domains lists all t0 Domain IDs, stable_domains the subset with stable identity and type in both catalogs. Score unchanged and full frozen cohorts separately. The optional threshold changes the matching criterion for a sensitivity run. The paired block intervals are calculated at 80% only.

Run python3 compare.py collapse for integrated entry deduplication on one query at a time. Supply rows carrying acc (the integrated ID), member, id and fragments. The representative's support IDs identify the evidence requiring a separate new-signature check. A location is not itself evidence of a new signature.
