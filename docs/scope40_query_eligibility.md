# Why only 5,737 of the 15,177 SCOPe40 domains are benchmark queries

![Why only 5,737 of 15,177 SCOPe40 domains are benchmark queries](../figures/scope40_query_eligibility_scope208.png)

Files: [PNG](../figures/scope40_query_eligibility_scope208.png),
[SVG](../figures/scope40_query_eligibility_scope208.svg),
[PDF](../figures/scope40_query_eligibility_scope208.pdf).
Made by `scripts/scope40_query_eligibility.py` from
`data/scope40/scope_domains_scope208_astral40.tsv` (one row per domain of SCOPe 2.08, ASTRAL
40% identity set, copied from Sherlock
`$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope_domains.tsv`) and
`data/tea_scope40_rocx_files/foldseek.rocx`. Counts are in
`tables/scope40_query_eligibility_counts.tsv`.

## The rule

A domain is a benchmark query only if all three are true:

1. another domain is in the same family;
2. a domain is in the same superfamily, but in another family;
3. a domain is in the same fold, but in another superfamily.

The benchmark scores a query by the share of its family, superfamily and fold matches
found before its first hit to another fold. A query with no other domain at a level has
nothing to find at that level, so it cannot be scored there.

Where the code says this:

- Foldseek's benchmark, `scopbenchmark/scripts/bench.noselfhit.awk` line 24, in
  steineggerlab/foldseek-analysis (commit e2adae2):
  `famCnt[...] > 1 && sfamCnt[...] - famCnt[...] > 0 && foldCnt[...] - sfamCnt[...] > 0`.
- This repo, PR 232, `nextflow-runs/scope40-hitlists/bin/scope40_curves.py` lines 80-81
  at commit d09b7253: `famn > 0 & sfn > famn & foldn > sfn`, where `famn`, `sfn` and
  `foldn` (lines 73-75) count the other domains in the query's family, superfamily and fold.

The three checks are independent: each is computed over all 15,177 domains, not applied
one after another. Same fold but another superfamily is a fold match, counted as a
true hit at fold level (awk line 21), not ignored. Hits are counted only until the first
hit to another fold (awk line 18).

## Counts

| What | Domains | Out of | Share |
|---|---:|---:|---:|
| All domains, SCOPe 2.08 ASTRAL 40% | 15,177 | 15,177 | 100% |
| Check 1: another domain in the same family | 12,723 | 15,177 | 84% |
| Check 2: a domain in the same superfamily, other family | 13,275 | 15,177 | 87% |
| Check 3: a domain in the same fold, other superfamily | 7,409 | 15,177 | 49% |
| Checks 1 and 2 | 11,636 | 15,177 | 77% |
| Checks 1, 2 and 3: benchmark queries | 5,737 | 15,177 | 38% |
| Benchmark queries in `foldseek.rocx` | 5,713 | 15,177 | 38% |

Check 3 removes the most: 7,768 of 15,177 domains (51%) sit in a fold that has only one
superfamily. Every domain falls in exactly one of these rows:

| Check 1 | Check 2 | Check 3 | Domains |
|---|---|---|---:|
| pass | pass | fail | 5,899 |
| pass | pass | pass | 5,737 |
| fail | pass | fail | 844 |
| fail | pass | pass | 795 |
| pass | fail | fail | 564 |
| pass | fail | pass | 523 |
| fail | fail | fail | 461 |
| fail | fail | pass | 354 |
| | | total | 15,177 |

By SCOPe class:

| Class | Queries | Domains | Share |
|---|---:|---:|---:|
| a All alpha proteins | 1,018 | 2,644 | 39% |
| b All beta proteins | 1,748 | 3,059 | 57% |
| c Alpha and beta proteins (a/b) | 1,635 | 4,463 | 37% |
| d Alpha and beta proteins (a+b) | 1,109 | 3,653 | 30% |
| e Multi-domain proteins (alpha and beta) | 0 | 304 | 0% |
| f Membrane and cell surface proteins and peptides | 69 | 332 | 21% |
| g Small proteins | 158 | 722 | 22% |

Class e has no queries: each of its 74 folds has one superfamily, so check 3 always fails.

## The SCOPe levels and the worked example

Panel a draws the SCOPe 2.08 levels as a tree, filled with the real lineage of the query
`d1dlwa_` and some other members at each level. Names are from scop.berkeley.edu, SCOPe
2.08 (pages and the `api/v1/releases/2.08` API, read 2026-12-19).

| Level | Lineage of `d1dlwa_` | Other members drawn | Used by the benchmark |
|---|---|---|---|
| Root | SCOPe 2.08 | | everything outside fold a.1: 15,115 false matches |
| Class | a All alpha proteins | b All beta proteins; c to l, 10 more classes | not used |
| Fold | a.1 Globin-like | a.2 Long alpha-hairpin; 288 more of class a's 290 folds | 5 fold matches |
| Superfamily | a.1.1 Globin-like | a.1.2 alpha-helical ferredoxin | 52 superfamily matches |
| Family | a.1.1.1 Truncated hemoglobin | a.1.1.2 Globins; a.1.1.0 automated matches | 4 family matches |
| Protein | Protozoan/bacterial hemoglobin | automated matches | not used |
| Species | Ciliate (Paramecium caudatum) | Mycobacterium tuberculosis, HbN; 4 more species | not used |
| Domain | d1dlwa_ (the query) | d1uvya_, same species, not in the 40% set | the query |

The 52 superfamily matches sit in four other families: a.1.1.0, a.1.1.2 Globins,
a.1.1.3 Phycocyanin-like phycobilisome proteins and a.1.1.4 Nerve tissue mini-hemoglobin.
The 5 fold matches are the 5 domains of superfamily a.1.2.

What the levels mean, from the SCOPe 2.08 help page
(https://scop.berkeley.edu/help/ver=2.08#hierarchy): a superfamily groups families
"inferred to be from a common evolutionary ancestor"; levels above superfamily (fold and
class) group by structure and "do not imply homology". So the benchmark's family and
superfamily matches are relatives by evidence of ancestry, while a fold match shares only
the shape.

## The 24 queries missing from `foldseek.rocx`

`foldseek.rocx` lists 5,713 of the 5,737 queries. Its family counts show it was made with a
domain list that lacked 49 domains: the 48 two-chain domains (named `g…`) and `d6a1ia1`.

- 17 two-chain domains that are queries: g1apy.1, g1b35.1, g1f8v.1, g1gk9.1, g1k2x.1,
  g1ku8.1, g1o7d.1, g1o7d.2, g1o7d.3, g1or0.1, g1pvc.1, g1q7l.1, g1qqp.1, g1r8o.1,
  g1tme.1, g2a73.1, g2dbx.1.
- 6 one-chain domains whose only family partners are two-chain domains, so they fail
  check 1 without them: d2bbva_, d3bvxa1, d3bvxa2, d3bvxa3, d3cu7a6, d3ljqa_.
- 1 other: d6a1ia1 (family a.102.4.0). `foldseek.rocx` gives a.102.4.0 a family count of
  3; our table has 4. Its structure file is in our `pdbstyle-2.08` copy on Sherlock. Why it
  is missing from Foldseek's list is not known.

Removing those 49 domains and applying the rule again gives exactly the 5,713 names in
`foldseek.rocx`. The same is true of `mmseqs.rocx`, `3Di_exact.rocx` and
`3Di_sensitive.rocx` (5,713 rows each). TEA's `tea_all.rocx` and `eba.rocx` have all 5,737.

## Two things the code does that the figure shows only in a footnote, or not at all

- SCOPe's help page says its "automated matches" groups (codes ending in `.0`, such as
  a.1.1.0) "are not true families or proteins", but both scripts treat them as families.
  2,157 of the 5,737 queries sit in one. Panel a marks these groups with an asterisk.
- In `bench.noselfhit.awk` lines 26-27, the superfamily and fold shares divide by one more
  than the number of matches that exist: `sfamCnt - (famCnt - 1)` and
  `foldCnt - (sfamCnt - 1)`. For `d3ctaa2` (b.43.5.2: family of 2, superfamily of 6, so
  4 superfamily matches) `foldseek.rocx` reports 0.4 at superfamily level, which is
  2 ÷ 5, not 2 ÷ 4. A search that finds all 4 would score 0.8, not 1. This does not
  change who is a query.

## Not the Foldseek paper's set

The Foldseek paper used SCOPe 2.01 at 40% (11,211 domains,
`data/foldseek-analysis/scop_lookup.fix.tsv`). Only 2,426 of our 5,713 queries are in it. The match is by domain name only; it does
not check that a name has the same SCOPe code in 2.01 and 2.08. 12 of these 2,426 names
have a different code in 2.01. Ten moved only within their superfamily, mostly into a `.0`
family in 2.08 (for example d2oz4a1, b.1.1.3 in 2.01 and b.1.1.0 in 2.08). Two changed
superfamily or fold: d1ayoa_ (b.2.4.1 to b.1.29.1) and d1rz4a2 (a.118.1.18 to a.118.8.9).
