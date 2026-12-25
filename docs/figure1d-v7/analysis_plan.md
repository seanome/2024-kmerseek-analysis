# Figure 1d analysis plan (written 2026-12-19, before any new search output)

This plan is fixed before the release searches run. Changes after this commit are
listed at the bottom with the date and the reason. The machine-readable copy is
`settings_manifest.json` in this folder. Background reports from the same day:
`audit-kmerseek-060.md` (kmerseek 0.6.0 release vs RC1) and
`inventory-scope40-v060.md` (what the existing SCOPe40 outputs hold).

## Questions

1. **Primary.** At an E-value cut-off t, how many unrelated targets does kmerseek
   report per query, compared with the t that the E-value promises? Measured for
   three scores on the same regions: the raw run E-value, the step-adjusted run
   E-value, and the Karlin–Altschul (KA) E-value.
2. **Secondary.** At the same number of false hits per query, how many true
   relatives does each score keep, including relatives with low-complexity sequence?
3. **Mechanism.** How does the region-length-scaled estimate of Pr(same) (the chance
   that two aligned letters match by chance) change real relatives found and
   low-complexity chance matches, compared with the other composition rules?

## Why a rerun is needed

The existing v0.6 SCOPe40 outputs came from the 0.6.0-rc1 image, were filtered by a
Poisson rule the release removed, and were reduced to one best value per pair before
saving. The values each region needs (Pr(same), run length L, agreeing count A,
coordinates, score source) no longer exist. The release scoring code is the same as
RC1, so the indexes and KA fits are reused after a parity check (step 1 below).

## Fixed choices

- **Binary.** Docker image `olgabot/kmerseek:0.6.0`,
  `sha256:9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6`, built
  from tag v0.6.0 (`7adb89a`; `src/` identical to `defb2b0`).
- **Database.** SCOPe 2.08 ASTRAL 40%, 15,177 domains, unchanged real sequences.
- **Queries.** The 5,713 benchmark IDs in `data/tea_scope40_rocx_files/foldseek.rocx`
  (all within the 5,737 eligible; the 24 missing are listed in the inventory).
  Queries with no hits stay in every denominator.
- **Shuffled controls.** Dipeptide-preserving shuffles of those 5,713 queries. Seed 1
  is the existing FASTA (byte-identical across v040–v060 runs). Seeds 2 and 3 are
  added only if the seed-1 run shows the allocation can afford them; until then
  every result is labeled "one shuffle per query".
- **Settings, primary.** One setting per alphabet from PR 249 `selections.json`
  "curves" (chosen earlier by superfamily ROC on the real queries, which is
  disclosed in the text). `massspec18.k4.exact` is exact-only and is dropped, so
  22 settings, 22 alphabets, one vote each.
- **Settings, robustness.** The 8 other extended settings in PR 249 "all", only if
  time allows, reported separately and never averaged with the primary set.
- **Search flags.** The PR 249 extended-search settings, with the removed Poisson
  flags dropped, `--pr-same-from region-length-scaled`, and `--max-evalue inf` so
  no final E-value filter censors any score. Seed and extension filters as before,
  recorded in the manifest.
- **Scores.** Raw run = `region_run_evalue`. Step-adjusted run =
  raw × (1−p)/(−ln p) with p = that region's `region_pr_same`, using the release
  boundary rule (factor 1 when 1−p < 1e-12). KA = `region_ka_evalue` where the
  region has a valid fit. `region_evalue` is a mixed score and is not used as any
  of the three curves. `ka_chain` rows are kept apart.
- **Matched comparison.** Only regions with valid values for all three scores; then
  each score's minimum per ordered query–target pair, taken separately. The
  operational version (each score over all its scoreable regions) is reported
  next to it, with coverage.
- **Exclusions.** The shuffled query's own source domain is excluded as a target.
  A sensitivity table keeps it in.
- **Ratio.** For setting s, seed r, score m:
  H_srm(t) = pairs with min E_m ≤ t; R_sm(t) = Σ_r H_srm(t) / Σ_r (N_sr × t), with
  N = 5,713 per seed. Primary display: the median of R across the 22 settings.
- **Cut-offs.** 10^-3 to 10^1 at quarter-decade steps (17 points, inclusive), with
  full tables at 0.001, 0.01, 0.1, 1 and 10. Cut-off 100 only if uncensored.
- **Uncertainty.** 1,000 cluster-bootstrap draws by the original domain's SCOPe
  fold, random seed 20261219, keeping each query's settings, seeds and scores
  together. 95% intervals and paired contrasts of |R − 1| at 0.01, 0.1, 1 and 10.
  Points with fewer than 20 expected events are marked as sparse.
- **Real queries.** Same 22 settings on the 5,713 real queries. False hit = a
  different-fold target (PR 232 definition), a stand-in for unrelated. True
  relative = same family or same superfamily; fold reported separately.
- **Matched false-hit burden.** 0.01, 0.1 and 1 false hits per query. Cut-offs are
  chosen on 4 of 5 fold groups and tested on the 5th (fold groups split by SCOPe
  fold, seed 20261219); shuffled copies follow their source domain. Achieved
  burden is reported, and operating points that ties make unreachable are marked.
- **Low complexity.** Labels set before scores are read: `segmasker` (BLAST+,
  default window 12, locut 2.2, hicut 2.5) on the original 20-letter sequences.
  Region bins by overlap on the more-masked side: 0%, (0, 50%), ≥ 50%. Also
  reduced-alphabet entropy, dominant-class fraction and longest single-letter run.
- **Length bins.** A/k and L/k in [<1], [1, 1.25), [1.25, 2), [2, 4), ≥ 4; also by
  w = α/(A+α) and by region span. Counts and denominators shown for every bin.
- **Composition-rule study.** Settings hp_lehninger2.k15.c2, gbmr4.k13.c_max,
  protein20.k4.c_max and dayhoff6.k6.c_max (intermediate alphabet), with rules
  pair, region, region-scaled and region-length-scaled, on shuffled seed 1 and
  real queries. Raw vs step-adjusted compared at a fixed rule. Regression cases:
  DSPP decoy vs TBC1D10B, elastin decoy vs FMN2, notebook 344 HP k=19.

## Order of work

1. Pull the release image; 200-query parity check of RC1 vs release on the same
   index (regions, scores, run time, output size). Stop if scores differ.
2. Streaming reducer in place of `collapse_pairs.awk`: per pair, the minimum of
   each score over matched and over all scoreable regions, plus region-level
   counts at each cut-off. Tested against a direct count on a small search.
3. Seed 1, 22 settings, shuffled; then the same 22 on real queries.
4. Ratios, bootstrap, panel d; composition-rule study; low-complexity tables.
5. Decide on seeds 2 and 3 from measured cost.

## Changes after this commit

- 2026-12-23, corrections to the text above. The seed and extension filters are not in
  `settings_manifest.json`: the seed filter (`--min-shared-kmers 2`, `--threshold 0.0`) is in
  `analysis/figure1d-v7/main.nf` and each setting's mismatch penalty and x-drop are in
  `settings_flags.tsv`. "At most 4/19 = 0.21" in the next entry holds for the 2-class HP
  alphabets; for the two 3-class ones it is 6/21 = 0.29.

- 2026-12-19, before any new search output was read. Bin edges the plan named but did not
  fix: w = alpha/(A+alpha) in [0, 0.05), [0.05, 0.1), [0.1, 0.25), [0.25, 0.5), [0.5, 1];
  region span on the query in residues <30, [30, 60), [60, 120), [120, 240), >= 240. The w
  edges are set by the range w can take (at most 4/19 = 0.21 under the HP settings, up to
  0.91 under protein20 k = 4), not by any result. Code: `scripts/figure1d-v7/lowcomplexity/bins.py`.
- 2026-12-19. The notebook 344 regression case is its third printed region, the
  A0A0G2JKW9 dipeptide decoy against SRSF11 (decoy 4-36, target 104-136; SEG below 5%),
  which kmerseek's own tests do not pin. DSPP and elastin are notebook 344's other two
  printed regions. All three are searched against notebook 344's database (QfO 2020_04
  human proteome), hp_lehninger2 k = 19, so the E-values are on notebook 344's scale.

### 2026-12-19: seeds 2 and 3, and the 8 robustness settings, are run

Reason: measured cost from the gate-2 pilot (`parity-pilot.md`). The release search with the streaming
reducer takes about 12 s per 200 queries for hp_lehninger2.k15.c2 on 8 threads, so a full query set of
22 settings costs tens of CPU-hours, not the 246 CPU-hours estimated from RC1 accounting. Decision
(coordinator, at Olga's request):

- Seeds 2 and 3: dipeptide shuffles made with the same script, input, flags and Python as seed 1
  (`jobs/make_shuffles.sbatch`; seed 1 is remade first, and its md5 must equal the existing file's),
  searched with the 22 primary settings. Ratios then pool three seeds as in the formula above.
- The 8 robustness settings run on seeds 1–3 and on the real queries. They are reported apart from the
  primary 22 and never averaged with them.

The seed-1 primary searches already running are not repeated; the new tasks run as a second Nextflow
run (`tasks_extra.tsv`, launch dir `runs-extra`).

### 2026-12-19: composition-rule study searches use one index per rule

Reason: kmerseek 0.6.0 keeps Karlin-Altschul fits for one Pr(same) rule per index (`calibrate`
refuses another rule, main.rs:697-716; `search` ignores the stored K when the rule differs,
main.rs:766-782). The shared SCOPe40 indexes store region-length-scaled only, so under
`--ka-queries 0` the pair, region and region-scaled searches would have no KA E-value at all.
Each of the four settings gets a new index per rule (16), built with the release image from the
same FASTA by the v060 pipeline's index command (`--scaled 1`, 500 fit queries, x-drop 4 C), fit
at the setting's penalty only (`jobs/composition_indexes.sbatch`). The shared indexes are not
opened for writing. region-length-scaled is rebuilt as well, so all four rules are searched the
same way; its fit file is compared byte for byte with the shared index's. Outputs:
`$SCRATCH/scope/results-scope40-v060-release-fig1d/composition-rules/`. Searches stream into
`bin/reduce_regions_lc.py`, which writes `reduce_regions.py`'s tables by the same code plus the
region-length and low-complexity tables.

### 2026-12-19: definitions for the composition-rule tables, fixed before any rule-study output

- Low-complexity class of a hit: the SEG overlap of the region that gives the pair its minimum for
  that score, on the more-masked side, in the bins 0, (0, 0.5), >= 0.5. A low-complexity hit is
  one with overlap > 0; "mostly masked" is >= 0.5.
- Low complexity SEG misses after alphabet reduction: a hit whose minimising region has SEG
  overlap 0 on both sides but whose compared positions are mostly one class symbol, share of the
  most common symbol on the more biased side in [0, 0.6), [0.6, 0.8), >= 0.8.
- Rule contrasts: each rule against region-length-scaled (kmerseek's default), at nominal E <= 1
  and at matched burden. A relative "rescued" by rule X is a family or superfamily pair within
  the cut-off under X and not under region-length-scaled; a chance match "suppressed" is a
  shuffled-query pair within the cut-off under region-length-scaled and not under X, and the
  reverse for each.
- Concentration of chance hits: share of all shuffled-query hits at E <= 1 and 10 coming from the
  top 1% of queries (57 of 5,713) and the top 10, and the observed/expected ratio after removing
  that 1%.
- Scores compared across rules are the operational minima (run_o, step_o, ka_o): the matched
  set changes with the rule, because KA exists only where lambda > 0. Matched minima are
  tabulated too.

### 2026-12-19: composition-rule figure hides A / k bins with fewer than 1,000 regions

- Panel c of `composition_rules_scope40` plots chance hits per 1,000 regions searched. In a bin
  with a few hundred regions one hit moves the rate by several units and zero hits sits at the
  bottom of the axis, which read as a real drop. The figure now draws a bin only when at least
  1,000 regions were searched in it (`MIN_REGIONS` in `plot_composition.py`); the tables keep
  every bin with its count. Display only; no number in the tables changes.
- Results of the composition-rule study are in `docs/figure1d-v7/composition-rules.md`.

### 2026-12-19: composition-rule figure, row c draws zero bins in a strip below the log axis

- Row c had a symlog axis, which drew bins with 0 chance hits at a "0" tick on what reads as a
  log axis: in effect a pseudocount. Rates above 0 now go on a plain log axis, and bins with 0
  hits go as markers in a separate strip below it, labelled "0 hits", slightly offset so the
  four series stay visible. Lines join only neighbouring bins that both have hits. Every
  plotted value is the exact rate. The legend says row c shows region-scaled and
  region-length-scaled only. Display only; no table changes. Reason: coordinator review.
