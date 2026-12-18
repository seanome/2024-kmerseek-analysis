# Frozen secondary outcomes

Use Python 3.12. Supply one JSON request per command on stdin. Run the tests here with python3 -B -m unittest. The scorer assumes prior validation of release identity, evidence provenance, scan completeness, split disjointness, taxon and isoform resolution. It accepts normalized tables and never downloads current labels.

## Newly defined entries

    python3 secondary.py retrieval < retrieval.json

Example request

    {"reference":["a","b"],"membership":{"a":[],"b":["IPR1"]},
     "queries":{"q":["IPR1"]},"rankings":{"q":["a","b"]},"entries":["IPR1"],
     "strata":{"a":["Eukaryota",110],"b":["Eukaryota",120]}}

Supply the entire frozen reference with explicit absence from a successful later scan. Use a curated list of genuinely new domain/family entries with new member support after resolving remaps. Use one query per cluster. Supply distinct target IDs in pre-annotation rank order including unlabeled targets. An empty list indicates a completed search. Score each method and threshold arm independently against identical membership. When strata are supplied the scorer permutes entire target label vectors within superkingdom and length bins for 1,000 draws by default. This is a descriptive hit@10 null. Use the same pool, strata and draw count across arms. Eligibility and the denominator must be recomputed externally before truncating rankings for exclusion analyses.

## Experimental GO

    python3 secondary.py go < go.json

Use separate snapshots and a single ontology per invocation. Inputs are queries (stable IDs), old and later (each maps every query to arrays of [term, evidence code, pipe-separated qualifier]), predictions (method names mapping each query to term arrays), parents (t0 term to direct is_a and safe part_of parents), and root (t0 root ID). Provide the full acyclic parent graph including the root. Use canonical t0 IDs, retaining unmatched experimental terms to audit prior knowledge and later losses. Resolve annotations and taxon-specific qualifiers before scoring. Include explicit empty arrays. Use ips, kmerseek and mmseqs2 as method keys for the no-IPS partition. Set propagate false for direct terms or high_throughput true for the extended evidence codes. The primary output is descriptive agreement on proteins without prior experimental knowledge. Missing annotations are incomplete evidence. This command does not estimate Fmax or semantic distance.
