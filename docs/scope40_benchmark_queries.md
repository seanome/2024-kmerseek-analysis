# Why 5,713 of the 15,177 SCOPe40 domains are benchmark queries

![Which SCOPe40 domains are benchmark queries, and why](../figures/scope40_benchmark_queries_scope208.png)

SCOPe sorts protein domains into class > fold > superfamily > family. The benchmark gives each
query one score per level: the share of its family, superfamily and fold matches that rank above
its first false match. A domain with nothing to find at one of those levels has no score there,
so it is not used as a query. It can still be a target for other queries.

## The rule

A domain is a query if all three are true:

1. its family has another domain;
2. its superfamily has a domain in a different family;
3. its fold has a domain in a different superfamily.

Each domain takes all three tests. They are not nested: a domain can fail the first and pass the
other two. The rule is the same in Foldseek's `scopbenchmark/scripts/bench.noselfhit.awk`
(steineggerlab/foldseek-analysis) and in `domain_table()` of `scope40_curves.py` (PR 232).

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

The score files in `data/tea_scope40_rocx_files/` use two query lists. `tea_all.rocx` and
`eba.rocx` hold all 5,737 domains that pass the three tests. `foldseek.rocx`, `mmseqs.rocx`,
`3Di_exact.rocx` and `3Di_sensitive.rocx` all hold the same 5,713. So a mean over one of the first
two files and a mean over one of the other four are not over the same queries.

The 5,713 lack 24 domains that pass all three tests:

- 17 domains built from more than one chain (IDs starting with `g`; the file has none of them):
  g1apy.1, g1b35.1, g1f8v.1, g1gk9.1, g1k2x.1, g1ku8.1, g1o7d.1, g1o7d.2, g1o7d.3, g1or0.1,
  g1pvc.1, g1q7l.1, g1qqp.1, g1r8o.1, g1tme.1, g2a73.1, g2dbx.1
- 6 domains whose only family partners are such multi-chain domains:
  d2bbva_, d3bvxa1, d3bvxa2, d3bvxa3, d3cu7a6, d3ljqa_
- d6a1ia1. The file counts one domain fewer in its family (a.102.4.0) than SCOPe 2.08 does, so
  d6a1ia1 was not in the domain list the file was made from.

The four files with 5,713 queries were made from a domain list smaller than the 15,177 counted
here. The stored group sizes show that 20 of the 48 multi-chain domains are not targets there
either: the 17 that could be queries and 3 that could not. The other 28 are in folds with no query,
so the files cannot show whether they were left out too. They probably were. For 1,131 of the 5,713 queries the file counts a smaller
family, superfamily or fold than SCOPe 2.08 has. The counts in `tea_all.rocx` and `eba.rocx` match
the 15,177 for every query.

At least three more single-chain domains are missing. Without the multi-chain domains and
d6a1ia1, three folds are still one domain smaller in `foldseek.rocx`: a.5 (48, not 49), a.24 (80,
not 81) and a.60 (90, not 91). The file does not name these three. They cannot be queries, because every domain that can be one is accounted for above.

## Two things to know when reading scores

- Foldseek's script divides by one more than the number of superfamily or fold matches there are
  to find: 33, not 32, and 6, not 5, for myoglobin (`d1naza_`). Every superfamily and fold score in
  `foldseek.rocx` fits those divisors, so none can reach 1. PR 232 divides by the real number for
  its precision-recall and false-positives-per-query curves. This does not change which domains
  are queries.
- Families ending in `.0` are "automated matches", which SCOPe labels "not a true family". For a
  myoglobin query, a hit to one of the 22 domains in a.1.1.0 counts as a superfamily match.
  These families also affect which domains are queries. Of the 5,737, 2,157 are in a `.0` family.
  Another 562 pass the superfamily test only because of a `.0` family.

The Foldseek paper used an older set, SCOPe 2.01 at 40% (11,211 domains). The same rule gives
3,566 queries there.

## Rebuild

```bash
python scripts/scope40_benchmark_queries.py
```

Tables: `tables/scope40_benchmark_queries_counts.tsv` (with every combination of failed tests),
`_by_class.tsv` and `_missing_from_rocx.tsv`.
