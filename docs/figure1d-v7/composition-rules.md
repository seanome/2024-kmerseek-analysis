# Figure 1d supplement: which Pr(same) rule, and what low complexity adds

Written 2026-12-19 from the SCOPe40 searches with the kmerseek 0.6.0 release image. Definitions
were fixed in `analysis_plan.md` ("Changes after this commit") before any of these tables existed.

![Four Pr(same) rules on SCOPe40](../../data/figure1d-v7/lowcomplexity/composition/composition_rules_scope40.png)

`data/figure1d-v7/lowcomplexity/composition/composition_rules_scope40.{svg,pdf,png}`, drawn by
`analysis/figure1d-v7/bin/plot_composition.py` from the tables in the same folder.

## Answer

Length scaling (the region-length-scaled rule) keeps sensitivity. It does not buy specificity
once the cut-off is set to give the same number of chance hits.

- At a fixed nominal cut-off (step-adjusted E ≤ 1), region-length-scaled gives 8 to 20% fewer
  chance hits per shuffled query than region-scaled, and finds 2 to 4% fewer relatives. This
  trade follows from the formulas. For the same region, Pr(same) is highest under region, then
  region-length-scaled, then region-scaled, and a higher Pr(same) gives a higher E-value. So at a
  fixed cut-off region-scaled finds every hit that region-length-scaled finds, and
  region-length-scaled finds every hit that region finds (apart from the few regions chaining
  changes). The pair rule has no fixed place in this order.
- At a matched burden, where each rule gets the cut-off that gives 0.1 chance hits per query on
  held-out shuffled queries, region-length-scaled finds as many relatives as region-scaled or
  more (0 to 4% more), in all four settings.
- The region rule with no scaling does as well as region-length-scaled or better at matched
  burden (0 to 6% more relatives). Length scaling gains nothing over it on this benchmark.
- The pair rule (Pr(same) from whole-protein composition) finds the fewest relatives at matched
  burden in three settings. In hp_lehninger2 it ties region and region-length-scaled for the most
  (153), and region-scaled finds 151. For gbmr4 and dayhoff6 it finds 44% and
  69% as many as region-length-scaled.

## What was run

- 4 settings: hp_lehninger2 k = 15, gbmr4 k = 13, protein20 k = 4, dayhoff6 k = 6, all
  `--scaled 1`, each with the main run's mismatch penalty and x-drop.
- 4 rules: pair, region, region-scaled, region-length-scaled.
- 2 query sets: the 5,713 real SCOPe40 queries and the same queries shuffled with seed 1. The
  target is all 15,177 SCOPe40 domains.
- 32 searches in all, flags as the main run, with `--max-evalue inf`. Output is under
  `$SCRATCH/scope/results-scope40-v060-release-fig1d/composition-rules/`.

### One index per rule

An index stores a Karlin-Altschul fit (the E-value fit from shuffled database proteins) for one
rule only. `kmerseek calibrate` refuses a second rule, and `kmerseek search` ignores the stored
K when the search rule differs. The shared SCOPe40 indexes hold region-length-scaled fits only.
So the job `composition_indexes.sbatch` built 16 new indexes, one per setting and rule, with the
v0.6.0 pipeline's index command (`--ka-queries 500`). The shared indexes were not touched.

The rebuilt region-length-scaled fits match the shared ones byte for byte in all four settings
(`rls_fit_vs_shared.txt`). Every fit is in `fits.tsv`. Two fits are poor: gbmr4 region and gbmr4
region-length-scaled have K ≈ 0, a slope of 0.25 to 0.26 per nat where 1 is expected, and an
rms error of 0.28 to 0.30. The shared gbmr4 index has the same poor fit. The gbmr4 KA E-values
for those two rules are therefore not usable; the step-adjusted run E-value does not depend on
this fit.

### Checks on every search

- Pr(same) rebuilt in numpy from the residues matches kmerseek's `region_pr_same` for every
  region: no region off by more than 1e-12, the largest difference 1.7e-16.
- 1 region in 5,000 is also rebuilt by the pure-Python reference, largest difference 8.9e-16.
- kmerseek's CSV row count matches the reducer's in every search, and each search's rule and
  target count (15,177) are what the job asked for.
- The region-length-scaled searches give the same `pairs.parquet`, byte for byte, as the main
  Figure 1d searches, for all four settings, real and shuffled.

### The rule changes how regions chain

Pr(same) enters the chaining, so the rule changes the number of regions a little. The set of
query-target pairs is the same under every rule. Counts relative to region-length-scaled, real
queries (`coverage_by_rule.tsv`):

| setting | rows, region-length-scaled | pair | region | region-scaled |
|---|---|---|---|---|
| hp_lehninger2 k15 | 29,507,561 | +16,335 | −3,438 | +6,821 |
| gbmr4 k13 | 8,886,213 | +4,770 | −17 | +5,556 |
| protein20 k4 | 16,298,928 | −1,676 | −6,131 | −72 |
| dayhoff6 k6 | 270,247,114 | +124,793 | −4,752 | −89,444 |

## Results

Numbers are step-adjusted run E-values, minimum over each pair's regions (`step_o`), unless
named otherwise. "Relatives" are family and superfamily pairs; "chance hits" are hits of shuffled
queries.

### Chance hits per shuffled query at E ≤ 1 (expected: 1)

| setting | pair | region | region-scaled | region-length-scaled |
|---|---|---|---|---|
| hp_lehninger2 k15 | 0.64 | 0.57 | 0.64 | 0.58 |
| gbmr4 k13 | 0.53 | 1.19 | 1.48 | 1.26 |
| protein20 k4 | 0.97 | 0.44 | 0.90 | 0.82 |
| dayhoff6 k6 | 0.73 | 0.47 | 0.69 | 0.56 |

The raw run E-value gives fewer, 29 to 72% of the step-adjusted count under region-length-scaled
(protein20 0.24 against 0.82; `raw_vs_step.tsv`). gbmr4 is the only setting above 1.

### Relatives found at matched burden (step-adjusted E-value, every region; held out, cut-off from shuffled queries)

Family plus superfamily pairs found, at the cut-off that gives 0.1 chance hits per query. Each
cut-off is fit on 4 of 5 fold groups of queries and counted on the 5th (`matched_burden.tsv`):

| setting | pair | region | region-scaled | region-length-scaled |
|---|---|---|---|---|
| hp_lehninger2 k15 | 153 | 153 | 151 | 153 |
| gbmr4 k13 | 593 | 1,346 | 1,310 | 1,340 |
| protein20 k4 | 1,432 | 1,588 | 1,497 | 1,500 |
| dayhoff6 k6 | 846 | 1,258 | 1,182 | 1,224 |

The order region ≥ region-length-scaled ≥ region-scaled holds at 0.01 and 1 chance hits per
query, with the cut-off taken from real different-fold hits instead of shuffled queries (one
exception, with small counts: hp_lehninger2 at 0.01 from real hits gives region 62,
region-scaled 64, region-length-scaled 62), and for
the KA E-value at 0.1 (gbmr4 left out, as its region and region-length-scaled KA fits are poor).

### Rescued relatives and suppressed chance matches

`relatives_gained_lost.tsv` lists, for each rule against region-length-scaled, the hits only
one rule calls. At E ≤ 1 the rules nest: region-scaled adds hits and region removes hits. The
only exceptions come from chaining (2 dayhoff6 relatives that region-scaled misses). For hp_lehninger2, region-scaled adds 5 relatives and 377 chance hits. For
dayhoff6, it adds 71 relatives and 790 chance hits. At matched burden 0.1 the chance hits
that only one of the two rules calls are few and even (25 to 36 on each side). The relatives are
not even: region-length-scaled alone finds more in all four settings (3 against 1 in
hp_lehninger2, 43 against 13 in gbmr4, 21 against 18 in protein20, 49 against 7 in dayhoff6).

Two paired examples (`examples.tsv`), both dayhoff6. The first is a real family pair, d3t6ka_
against d3n53a1, that region-length-scaled calls at E ≤ 1 and region-scaled does not. Under
region-scaled its best region is a 114-residue chain with E = 4.6. Under region-length-scaled it
is this 20-residue region, E = 0.93:

```text
d3t6ka_   AGANDYLAKPFEPQELVYRV
           || ||| |||    |  |      10 of 20 amino acids identical
d3n53a1   SGADDYLTKPFNRNDLLSRI

dayhoff6  bbbccfebdbfcbcceefde
          |||||||||||| |||| ||     18 of 20 classes agree
          bbbccfebdbfcdcceebde
```

The second is a shuffled query that only region-scaled calls, d4gqph_ against d1a32a_: E = 0.96
under region-scaled, 5.3 under region-length-scaled. All 12 positions agree after reduction,
though only 4 amino acids are identical:

```text
d4gqph_   SGGGNLQVTIVT     (shuffled)
           |    |  | |               4 of 12 amino acids identical
d1a32a_   TGSPEVQIAILT

dayhoff6  bbbbcecebeeb
          ||||||||||||             12 of 12 classes agree
          bbbbcecebeeb
```

### Low complexity

Of the chance hits at E ≤ 1 under region-length-scaled, 11 to 15% have a best region that SEG
masks in part on at least one side (`hits_lc.tsv`):

| setting | all | SEG masks none | SEG masks under half | SEG masks half or more |
|---|---|---|---|---|
| hp_lehninger2 k15 | 0.578 | 0.493 | 0.071 | 0.013 |
| gbmr4 k13 | 1.258 | 1.116 | 0.096 | 0.045 |
| protein20 k4 | 0.821 | 0.734 | 0.023 | 0.064 |
| dayhoff6 k6 | 0.555 | 0.496 | 0.028 | 0.030 |

(chance hits per shuffled query). Under region-length-scaled, regions that SEG misses but that are made mostly of one
class after reduction (one class ≥ 80% of the compared positions) give at most 0.0007 chance
hits per query.

Per 1,000 regions searched, the chance-hit rate rises with A / k, the number of
agreeing positions over k, except from the 2 to 4 bin to the last bin for SEG-masked regions in hp_lehninger2, which has 4 chance hits (panel c; `bins_a_by_seg.tsv` and `bins_long.tsv` carry every bin with
its count of regions searched). In every bin panel c draws, regions with some SEG
masking are not more often chance hits than regions without.

### Chance hits are spread over many queries

At step-adjusted E ≤ 1 (every region) the top 1% of queries (57 of 5,713) give 4 to 9% of
chance hits (5 to 18% with the raw run E-value, 6 to 12% with Karlin–Altschul), and the top 10
queries give 1 to 2% (`concentration.tsv`). Half of the chance hits come from 620 to 1,229
queries. Removing the top 1% lowers chance hits per query by 3 to 8%. The median SEG-masked share
of those top queries is 0, as for all queries. So a few biased queries do not carry the chance hits, in gbmr4 (the one setting above 1 here) or in the other three.

## Limits

- SCOPe40 holds structured domains. Proteins with long disordered or low-complexity stretches
  are rare in it, so the low-complexity share above is likely lower than in a proteome search.
- One shuffle seed (seed 1) for the rule study; the main run has seeds 1 to 3.
- The shuffle keeps composition but not the placement of low-complexity tracts. A control that
  shuffles only outside SEG tracts was not run.
- The committed bins (`bins_a_by_seg.tsv`, `bins_long.tsv`, panel c) were reduced before
  `reduce_regions_lc.py` left out each shuffled query's hits to its own source domain, so they
  still count them as chance hits. Only protein20 k4 has many: 268–288 of its 4,981 chance-hit
  regions at step E ≤ 1 under region-length-scaled (5.4–5.8%); dayhoff6 15–16 of 3,187, gbmr4
  3–4 of 7,189, hp_lehninger2 none. Over all bins, protein20's rates are that much too high until
  `jobs/composition_search.sbatch` is rerun (code review of PR 269, 2026-12-21); a single bin can be
  off by more, such as A / k from 1 to 1.25, which has only 10 or 11 chance-hit regions.
- `concentration_top_queries.tsv` and `examples.tsv` also predate the fixed tie order in
  `analyze_composition.py`: where queries tie at the cut (in gbmr4 region `ka_o` all ten listed
  have 0 hits) the rows listed were picked arbitrarily. The same rerun rewrites them.
- Panel c shows region-scaled and region-length-scaled only. It shows an A / k bin only when at
  least 1,000 regions were searched in it; the tables keep every bin. Rates above 0 are on a log
  axis; bins with 0 chance hits are drawn in a separate strip below it, labelled "0 hits".

## Reproduce

Each job's header has its `sbatch` line. First, once: `scripts/figure1d-v7/lowcomplexity/setup.sbatch`
makes the conda environment, and the main run (`results.md`, "Rebuild") writes the query files
`$SCRATCH/scope/results-scope40-v060-release-fig1d/inputs/queries.{real,shuffled_seed1}.fa`. Then, on
Sherlock from the clone's top folder; each job waits for the ones it needs:

```bash
mkdir -p /scratch/users/olgabot/fig1d-v7-lowcomplexity/logs   # Slurm does not make this folder
job=analysis/figure1d-v7/jobs
idx=$(sbatch --parsable $job/composition_indexes.sbatch)
hp=$(sbatch --parsable --dependency=afterok:$idx --array=1-8   --mem=40G  --time=02:00:00 $job/composition_search.sbatch)
gb=$(sbatch --parsable --dependency=afterok:$idx --array=9-16  --mem=16G  --time=01:00:00 $job/composition_search.sbatch)
aa=$(sbatch --parsable --dependency=afterok:$idx --array=17-24 --mem=20G  --time=01:00:00 $job/composition_search.sbatch)
da=$(sbatch --parsable --dependency=afterok:$idx --array=25-32 --mem=110G --time=10:00:00 $job/composition_search.sbatch)
sbatch --dependency=afterok:$hp:$gb:$aa:$da $job/composition_analyze.sbatch
```

When it is done, copy
`$SCRATCH/scope/results-scope40-v060-release-fig1d/composition-rules/tables/` and, from
`composition-rules/indexes/` beside it, `fits.tsv` and `rls_fit_vs_shared.txt` to
`data/figure1d-v7/lowcomplexity/composition/` and draw the figure:

```bash
python analysis/figure1d-v7/bin/plot_composition.py \
  --tables data/figure1d-v7/lowcomplexity/composition \
  --regression data/figure1d-v7/lowcomplexity/regression/regression_cases.tsv \
  --out data/figure1d-v7/lowcomplexity/composition/composition_rules_scope40
```
