# Why only 5,737 of the 15,177 SCOPe40 domains can be benchmark queries

![Which SCOPe40 domains are benchmark queries, and why](../figures/scope40_benchmark_queries_scope208.png)

SCOPe sorts protein domains into class > fold > superfamily > family. The benchmark gives each
query one score per level: the share of its family, superfamily and fold matches that rank above
its first false match. A domain with nothing to find at one of those levels has no score there,
so it is not used as a query. It can still be a target for other queries. SCOPe40 is SCOPe 2.08 cut
down (by ASTRAL) to domains with under 40% sequence identity to each other.

The rule gives 5,737 queries. Some score files, `foldseek.rocx` among them, use 5,713 of these; the
section "From 5,737 to 5,713" says why.

## The rule

A domain can be a query if all three are true:

1. its family has another domain;
2. its superfamily has a domain in a different family;
3. its fold has a domain in a different superfamily.

Each domain takes all three tests. They are not nested: a domain can fail the first and pass the
other two. The rule is the same in Foldseek's `scopbenchmark/scripts/bench.noselfhit.awk`
(steineggerlab/foldseek-analysis) and in `queries()` of
`nextflow-runs/scope40-hitlists/bin/score_hitlist.py`.

Two scripts here use a different rule:
`nextflow-runs/scope40-benchmark-aws/bin/evaluate_scope40.py` and
`nextflow-runs/scope40-foldseek-pdb/bin/evaluate_foldseek_scope.py` keep every query whose hits include
its own family, and score 0 at a level with nothing to find. Do not compare their means with the
means here. Notebook 066 explains the 5,713 as domains with another domain in the superfamily; that
rule would give 14,362.

## Counts

All counts are out of 15,177 domains (SCOPe 2.08, ASTRAL 40% identity).

| Test | Pass | Fail |
|---|---:|---:|
| another domain in the family | 12,723 | 2,454 |
| another family in the superfamily | 13,275 | 1,902 |
| another superfamily in the fold | 7,409 | 7,768 |
| **all three** | **5,737** | **9,440** |

Applied one after another, in the order above: 15,177 → 12,723 → 11,636 → 5,737. The order
changes the middle numbers, not the last one.

The fold test removes the most: 5,899 domains fail it and nothing else. In this set 1,112 of the
1,257 folds have one superfamily. One is the Rossmann fold (c.2, 372 domains). All 74 folds of
class e are like this, so class e has no queries.

| Class | Domains | Can be queries |
|---|---:|---:|
| a, all alpha | 2,644 | 1,018 (39%) |
| b, all beta | 3,059 | 1,748 (57%) |
| c, alpha/beta | 4,463 | 1,635 (37%) |
| d, alpha+beta | 3,653 | 1,109 (30%) |
| e, multi-domain | 304 | 0 (0%) |
| f, membrane and cell surface | 332 | 69 (21%) |
| g, small proteins | 722 | 158 (22%) |

## From 5,737 to 5,713

The script reads six score files from `data/tea_scope40_rocx_files/`. They use two query lists:

- `tea_all.rocx` and `eba.rocx` hold all 5,737 domains that pass the three tests;
- `foldseek.rocx`, `mmseqs.rocx`, `3Di_exact.rocx` and `3Di_sensitive.rocx` all hold the same 5,713.

So a mean over one of the first two and a mean over one of the other four are not over the same
queries. The other 35 score files in that folder use other lists: the seven in `exhaustive/` hold
4,827 queries, and `tea_fold_1` to `tea_fold_4` split the 5,737 into four parts. The files in
`ablations/` use those same four parts, except `esm-3b_fold_4.rocx`, which holds all 5,737.

The 5,713 lack 24 domains that pass all three tests:

- 17 domains built from more than one chain (IDs starting with `g`):
  g1apy.1, g1b35.1, g1f8v.1, g1gk9.1, g1k2x.1, g1ku8.1, g1o7d.1, g1o7d.2, g1o7d.3, g1or0.1,
  g1pvc.1, g1q7l.1, g1qqp.1, g1r8o.1, g1tme.1, g2a73.1, g2dbx.1
- 6 domains whose family has no other domain except such multi-chain ones:
  d2bbva_, d3bvxa1, d3bvxa2, d3bvxa3, d3cu7a6, d3ljqa_
- d6a1ia1. `foldseek.rocx` counts 3 domains in its family (a.102.4.0) and SCOPe 2.08 has 4, so
  d6a1ia1 was not in the domain list the file was made from.

Those four files were made from a domain list smaller than the 15,177 counted here. For 1,131 of
their 5,713 queries they count a smaller family, superfamily or fold than SCOPe 2.08 has. The counts
in `tea_all.rocx` and `eba.rocx` match the 15,177 for every query.

What the smaller list lacks:

- The 17 multi-chain domains above and d6a1ia1 were certainly not in it: each would have been a query.
- The other 31 multi-chain domains were probably not in it either. For three of them (g1avo.1,
  g1bi6.2, g3n55.1) the group sizes fit that, but another missing domain would explain the sizes as
  well. The other 28 are in folds with no query, so the files say nothing about them.
- At least three more single-chain domains were missing. With the multi-chain domains and d6a1ia1
  taken out, three folds are still one domain smaller in the four files: a.5 (48, not 49), a.24 (80, not
  81) and a.60 (90, not 91). The missing domain is in superfamily a.24.10 (8, not 9) and in a.60.2 (14,
  not 15); for a.5 the files do not say. None of the three can be a query, because every domain that can
  be one is accounted for above.

This matters when scoring a new search. In Foldseek's per-query script, a hit to a domain that is
not in the domain list counts as a false match and ends that query's score. Search and score with the
same domain list.

## Two things to know when reading scores

- Foldseek's per-query script (`bench.noselfhit.awk`) divides by one more than the number of
  superfamily or fold matches there are to find: 33, not 32, and 6, not 5, for myoglobin (`d1naza_`).
  Every superfamily and fold score in all six files fits those divisors, using the group sizes stored in
  each file, so none can reach 1. Family scores are divided by the real number. Foldseek's
  precision-recall script (`bench.fdr.noselfhit.awk`) and PR 232's curves divide by the real number at
  every level. `score_hitlist.py` writes both: `sensitivity` (real number) and
  `sensitivity_foldseek_script` (one more). Compare scores only when they use the same divisor. This does not
  change which domains are queries.
- Families ending in `.0` are "automated matches", which SCOPe labels "not a true family". For a
  myoglobin query, a hit to one of the 22 domains in a.1.1.0 counts as a superfamily match.
  Of the 5,737 queries, 2,157 are in a `.0` family themselves. For those, a "family match" only means
  another automated match in the same superfamily. Another 562 pass the superfamily test only because
  of a `.0` family.

The Foldseek paper used an older set, SCOPe 2.01 at 40% (11,211 domains, in
`data/foldseek-analysis/scop_lookup.fix.tsv`). The same rule gives 3,566 queries there.

## Rebuild

```bash
conda run -n 2025-kmerseek-analysis python scripts/scope40_benchmark_queries.py
```

The environment is in `environment-2025-kmerseek-analysis.yml`. The script prints the numbers in this
note that come from the score files and from SCOPe 2.01. It stops before writing anything if the rule
does not give the query lists the score files have.

Tables: `tables/scope40_benchmark_queries_counts.tsv` (with every combination of failed tests),
`_by_class.tsv` and `_missing_from_rocx.tsv`. Tests: `scripts/tests/test_scope40_benchmark_queries.py`.
