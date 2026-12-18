# SCOPe40 seed contacts

The primary question is whether an experimentally observed nucleotide phosphate touches both domains at the same offset within a trace-confirmed shared seed more often than expected under within-domain translations. The unit is one directed pair. A family or superfamily name alone provides no contact evidence.

From this directory use Python 3.10+ with the standard library.

    python -B -m unittest -v
    python contacts.py pairs.tsv --require-baseline
    python contacts.py pairs.tsv --require-baseline --domains mapped.jsonl --traces traces.jsonl > report.json

Use the unmodified scope40_kmerseek_only_pairs_detail.tsv from the archived PR #249 analysis as pairs.tsv. The first command using the TSV alone checks the archive and explicitly returns unavailable for the contact result. The strict flag checks its SHA256, 2,294 directed pairs, 1,805 unordered pairs and three disjoint relationship counts. For a different frozen reproduction omit the flag and retain both digests. This script consumes the result of the original per-query search comparison. It does not rerank raw hits.

## Input contract

Supply UTF-8 JSON Lines with one object per line. Archive the upstream source, command and mapping provenance with the two tables. The booleans below attest upstream checks. This code cannot verify a Kmerseek trace against raw search data or align PDB coordinates to SCOPe. Leave unavailable records out. Never set these flags for candidates or predicted structures.

* Each domain has id, assembly_verified, residues and ligands. Verify the first experimental model and matching author assembly, insertion codes, altloc occupancy, unique offsets, chain boundaries and sequence against the precise SCOPe domain before setting assembly_verified. Use coordinates in Å in a common frame per domain.
* residues is a sequence-length array. Each item is null or an object with segment (a unique string per continuous run), complete (true only with unambiguous mapping and full heavy atoms), and xyz (array of heavy atom [x,y,z] triples). Mark discontinuities with distinct segment IDs. A null splits a run.
* ligands contains objects with ccd, verified, xyz (atom name to [x,y,z]) and phosphate (all expected phosphate atom names, phosphorus plus directly bound oxygens including bridges). Use a reviewed CCD atom map and consistent positive-occupancy conformer. Require confirmed molecule identity before setting verified. The primary pool is ATP, GTP, NAD, NAP and FAD. Each ligand must have its complete phosphate group and a heavy atom within 5 Å of any complete domain residue.
* Each trace object has qid, tid, arm equal to "real", verified and seeds. Require matching real 0.6.0 settings, calibrated index, region scores and complete seed records from the original or reconciled replay. Each seed carries setting (exact string from the TSV), k, q and t. Starts q and t are zero-based in the full domain sequence. Include every occurrence across all contributing settings. Missing traces remain in the cohort flow. Shuffled offsets are prohibited.

For example, this illustrates the trace schema for one contributing setting.

    {"qid":"example1","tid":"example2","arm":"real","verified":true,"seeds":[{"setting":"dayhoff6.k6.c_max","k":6,"q":1,"t":5}]}

## Interpreting the report

The first contrast uses 4.0 Å. The other cutoffs and exclusions are exploratory. A pair scores once if any linked offset hits phosphate in both structures. The distance field is the minimum over links of the larger endpoint distance. All seeds in a continuous segment shift together, independently per segment and endpoint. Placements preserve linked offsets and observable residues. Use all placements including identity through 1,000, otherwise take a deterministic uniform sample without replacement. Exclude pairs without an alternative placement.

Observed and expected are counts. Difference averages the paired indicator minus each pair's own mean null indicator. Zero rates have a null log ratio and remain distinguishable by the counts. The interval uses 2,000 whole-fold bootstrap draws with replacement and equal weight per directed pair. Single-fold intervals are unavailable and fewer than 20 folds are descriptive. Each exclusion drops pairs with either endpoint in the named superfamilies. The surviving pair's null is unchanged because it uses only that pair.

The primary analysis is conditional on structural and trace availability. It does not establish causation. Full assembly extraction, verification of raw trace evidence, comparator matching, composition and exposure matching, shuffled-target controls and additional ligand classes require separate inputs and analyses.

## Check query eligibility and superfamily enrichment

With PR #249 at e7f1a4a373705298765731e3fbe5464eaf0fcd97 checked out separately, set DATA to its docs/scope40-v060 directory. Run from this directory with a fresh output path.

    python3 cohort/describe.py "$DATA/scope_domains.tsv" "$DATA/scope40_kmerseek_only_pairs_detail.tsv" reproduced
    diff -ru cohort/baseline reproduced

The archived set has 2,294 directed pairs. Requiring a nonself family relative, a different family within the superfamily and a different superfamily within the fold leaves 5,737 eligible queries and 732 of those pairs. Only queries are filtered. In summary.json, domains, directed, tiers, unordered and the eligibility counts describe the input. The retained and within-superfamily counts apply each listed exclusion to both endpoints.

Excluding c.37.1, c.2.1 and c.3.1 together leaves 1,092 directed pairs, including 314 within-superfamily pairs out of 706,614 possibilities. The top ten use the unfiltered within-superfamily rate relative to 1,516 / 968,020. The denominator for a group of size n is n times (n−1). Ties favor more hits, then accession order. Each top group has only one or two hits. These descriptive rankings are sensitive to small denominators. They cannot establish nucleotide binding or explain why a search succeeded.
