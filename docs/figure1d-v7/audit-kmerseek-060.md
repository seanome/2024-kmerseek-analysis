# Audit of kmerseek 0.6.0 scoring for Figure 1d

Written by Claude Code (Opus 5.5) at Olga's request, 2026-12-19. Read-only: no repo, branch or
Sherlock file was changed. Sherlock work was light inspection on login node sh04-ln03,
following /etc/agents/AGENTS.md.

Line numbers are at release commit `defb2b072eace01bcb809e4dd525c0acf3de007e` (short `defb2b0`)
unless another commit is named. The tag `v0.6.0` points at merge commit `7adb89a`, whose tree
differs from `defb2b0` only in `.github/pull_request_template.md` and
`.github/workflows/pr-learned.yml` (`git diff --stat defb2b0 v0.6.0`), so every `src/` citation
holds for the tag too. RC1 is commit `7fc717401f1b08f7454641ded436677ac0b9efb8` (short `7fc7174`).
There is no `v0.6.0-rc1` git tag; RC1 is identified by the image label below.

## Findings

| # | Question | Finding |
|---|---|---|
| 1a | Image behind `$SCRATCH/scope/results-scope40-alphabet-ksize-v060` | RC1. All 1,998 tasks in `runs/v060-all/scope40_v040.2026-12-15-1033.trace.txt` used `docker.io/olgabot/kmerseek:0.6.0-rc1-py`, digest `sha256:f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2`, label `org.opencontainers.image.revision = 7fc7174`. All 1,998 tasks finished with exit 0; none came from the cache. |
| 1b | Final release image | Docker Hub `olgabot/kmerseek:0.6.0` and `0.6.0-7adb89a`, both `sha256:9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6`, pushed 2026-12-17. This image is not in `$SCRATCH/apptainer-cache` and was not used for any v060 SCOPe40 result. |
| 1c | RC1 against release, scoring | Per-region scoring is the same: `evalue.rs` is unchanged, and the only code changes in `search.rs` are the pair filter and the removed Poisson columns. Index format is the same (`SCHEMA_VERSION = 8` at both commits, `index.rs:50`). |
| 1d | RC1 against release, filter | **Changed.** RC1 kept a pair when the whole-query Poisson p < `--max-query-pvalue` (0.05) **or** the best region's Poisson score > `--min-region-score` (1.3, a region tail p of about 0.05) (`7fc7174:search.rs:741-745, 2705`; `7fc7174:main.rs:260-272, 1078`). RC1 had no E-value cut. The release keeps a pair when its lowest `region_evalue` <= `--max-evalue` (default 10) (`search.rs:725-727, 2597-2602`; `main.rs:258-264, 606-613`). The SCOPe40 v060 run passed `--max-query-pvalue 0.05 --min-region-score 1.3` explicitly (`main.nf` search process), so its tables are censored by a Poisson rule that the release no longer has and cannot reproduce. |
| 1e | RC1 against release, columns | RC1 has 55 CSV columns. The release has 52: PR 179 dropped `query_poisson_pvalue`, `region_poisson_score` and `region_tail_probability`. No other column changed. |
| 1f | RC1 against release, defaults | The `--max-evalue` default is 10 in the release; RC1 had no such flag. The `--pr-same-from` default is `region-length-scaled` at both commits (`main.rs:125` now takes it from `PrSameScope::default()`, `search.rs:384-385`). |
| 3 | Is `region_evalue` a mixed score? | Yes. It is `region_ka_evalue` whenever that exists, labelled `ka` (one region) or `ka_chain` (a chain of two or more). Otherwise it is `region_run_evalue x step factor`, labelled `run_step`. When neither exists it is empty (`search.rs:1337-1344`). |
| 3 | Where the step-adjusted run E-value appears | Only in `region_evalue` on `run_step` rows. On `ka` and `ka_chain` rows the step-adjusted run E-value is not written anywhere. It has to be rebuilt as `region_run_evalue x f(region_pr_same)`. |
| 4 | Step factor | `f(p) = (1-p)/(-ln p)`; `f = 1` when `1-p < 1e-12`, which also covers p > 1 (`evalue.rs:624-631`). Python below matches all 8 Rust fixtures exactly. |
| 5 | Region-length-scaled formula | Confirmed: `p = min(1, p_region x B^w)`, `w = alpha/(A+alpha)`, `B = (sum_c sqrt(f_q,c f_t,c))^2`, `alpha = 2 x (number of classes present in both proteins)` (`search.rs:413, 436-454, 530-559, 613-620`). |
| 5 | Does the rule change regions? | It does not change seeding or extension. It can change chaining, and so the set of rows: a chain member's lambda uses its own `pr_same` (`search.rs:3726-3731`). It changes which regions get a KA E-value, and the KA fit itself, which is stored per rule (`index.rs:76-84`). |
| 6 | Is `--max-evalue inf` accepted? | Yes (`main.rs:606-613`, test `main.rs:1673-1680`). With `inf` every candidate pair is written, even one with no E-value (`search.rs:726`). The cut is on the pair's lowest `region_evalue`, the mixed score. |
| 7 | What one E-value counts | `run`: expected chance runs of length L or more for this query against the whole database. `ka`: expected chance HSPs (local ungapped alignments) of score S or more for this query against the database. `ka_chain`: the sum-statistic P-value times the number of targets. None of the three counts distinct targets. |

## 1. Release identity

The first-parent history of `v0.6.0` is `918b5b4` (PR 174), then `ec0eba5` (175), `9883f1f` (176),
`ec593ca` (177) and `7adb89a` (178, which merges `defb2b0`). `defb2b0` is the tip of the PR 178
branch and has PR 179 merged into it (`efb5346`). `git log 7fc7174..defb2b0` lists 28 commits.
Of these, only PR 179 (`9ef846d` and its follow-ups) changes code that affects results; the rest
are documentation, tests, figures, scripts and review fixes.

Rust diffs from `7fc7174` to `defb2b0` that touch scoring, filters or output:

- `search.rs`: `SearchFilters.max_query_pvalue` and `min_region_score` are replaced by
  `max_evalue`. `scopes_pass` is replaced by `evalue_passes`. `query_poisson_pvalue`,
  `MatchedRegion.poisson_score`, `tail_probability` and `neg_log10_score` are removed, along
  with their three CSV columns. Chains no longer carry the Poisson score of their strongest
  member.
- `main.rs`: the `--max-query-pvalue`, `--min-region-score` and `--max-pvalue` flags are
  removed and `--max-evalue` (default 10, `parse_max_evalue`) is added. The `--pr-same-from`
  default is written as `default_value_t` (same value, `region-length-scaled`).
- `index.rs`: documentation only.
- No change to `evalue.rs`, to the step factor, to Pr(same), to the KA fit, to extension or to
  chaining, and no change to `SCHEMA_VERSION`.
- `search.rs` doc comments: an unknown stored rule falls back to `RegionLengthScaled`. Only
  the comment changed; the code was already the same at RC1.

Image provenance on Sherlock:

- Launch: `$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-all`.
  `.nextflow.log` line 1 shows the command:
  `--kmerseek_image 'docker.io/olgabot/kmerseek:0.6.0-rc1-py' --pr_same_from region-length-scaled --kmerseek_exact_flags true --results_tag v060 ...`.
  The run started 2026-12-15 10:33 and finished at 21:50; head job 55957590.
- The cached image file `$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img`
  has base digest `sha256:f7fc3df4...71c7a2`, revision `7fc7174` and version `0.6.0-rc1-py`.
  The `.img` file's own sha256 is `c3f4d8611db6a47adca40de0e6dcf51b6496c47d7e538440529b150ed64abe70`.
- `kmerseek --version` in that image prints `kmerseek 0.6.0`. Its `search --help` lists
  `--max-query-pvalue [default: 0.05]`, `--min-region-score` and `--max-pvalue`, and has no
  `--max-evalue`. The version string alone cannot tell RC1 from the release; the help text can.
- Index metadata (for example `indexes/scope40.hp_lehninger2.k19.pr-same-from-region-length-scaled.kmerseek.rocksdb/index.log`)
  shows `Pr(same class) rule stored in the index: region-length-scaled`, plus
  `calibrated.C<penalty>` files and `ka_survival.C<penalty>.csv` fits. At C 1.006 the fit was
  refused ("too few to fit; nothing stored"). All 300 index folders have the
  `.pr-same-from-region-length-scaled` segment.
- The pipeline's search step also matters for reuse: `--ka-queries 0` (so no fit is made at
  search time), `--chain-max-gap 30 --chain-max-shift 10`, and the output piped through
  `bin/collapse_pairs.awk`. That script keeps one row per pair, with each score column's best
  value taken separately, and drops every other column. So the published
  `pairs/*.pairs.parquet` hold no per-region `region_pr_same`, run length, span or source, and
  step-adjusted values cannot be rebuilt from them.

**Verdict:** the v060 SCOPe40 results are RC1. Per-region E-values should equal the
release's for the same regions, but the rows were filtered by the RC1 Poisson rule and then
collapsed to pairs. They cannot serve the matched three-score comparison; the needed settings
should be rerun on `0.6.0` (`sha256:9f804041...ecb8d6`) with `--max-evalue inf` and per-region
output kept.

## 2. PRs 174 to 179

| PR | Merge | What it changed |
|---|---|---|
| 174 | `918b5b4` | Adds `--pr-same-from region-scaled` and `region-database`. The index stores the class composition, counted during indexing, plus the rule. KA fits are stored under a key for each rule. |
| 175 | `ec0eba5` | Adds `region-length-scaled` (first named `region-part-scaled`). The overlap B is raised to the share of the count that comes from pseudo-counts, so the correction fades as A grows. PR table (hp_lehninger2 k 19, run E-value): DSPP decoy against TBC1D10B, `region` 7.5, `region-length-scaled` 3.9, `region-scaled` 1.7e-4. Elastin decoy against FMN2: 1.4 million, 1.4 million and 37,850. Chance hits per query at run E 1 (mid-p): yeast 0.51-1.43, mouse 0.60-1.63. |
| 176 | `9883f1f` | `region_evalue` = run E-value x step factor when there is no KA E-value. The label changes from `run` to `run_step`. Adds `run_step_factor`, `run_evalue_step` and `EvalueSource::RunStep`. Pins that moved: each new value is the old one times f(p). |
| 177 | `ec593ca` | Default `--pr-same-from` becomes `region-length-scaled`; `protein` is renamed `pair` (the alias `protein` is kept). |
| 178 | `7adb89a` | Release: version 0.6.0, CHANGELOG, README, validation and review docs. Includes 179. |
| 179 | `efb5346` (into the 178 branch) | `--max-evalue` (default 10) on the lowest region E-value replaces the Poisson OR-filter. Removes three Poisson columns. Adds the Sherlock filter check (`scripts/evalue_only_filter_check.sbatch`) and `docs/validation/0.6.0/kept.tsv`. |

`docs/release-0.6.0-validation.md` (defb2b0) measured which pairs are kept by the old Poisson
filter against `E <= 10`, in default extended searches. The setup is 25 real proteins plus
500 dipeptide shuffles, with each query's own 20 shuffles left out, and a fit for each
alphabet. Counts:

| Alphabet, k | BCL-2 pairs (of 90) | other real pairs (of 510) | decoy pairs (of 12,000) |
|---|---|---|---|
| hp_lehninger2, 15 | 72 → 19 | 311 → 12 | 6,597 → 217 |
| gbmr4, 10 | 85 → 39 | 443 → 17 | 9,303 → 225 |
| protein20, 5 | 20 → 20 | 12 → 4 | 206 → 94 |

The document says this is not a calibration experiment, and that the protein20 fit used only 7
bins. It also records DSPP at E = 3.3: above 1, but kept at the default cut of 10.

`scripts/plot_run_evalue_step_decoys.py` draws hard-coded counts copied from the Rust test
`region_run_evalue_on_2mer_shuffled_decoys` (`src/rust/tests/test_run_evalue.rs`, doc comment
at lines 372-400). The setup is an exact search (so every row is `run_step`), 25 queries
against 500 decoys with each query's own 20 left out, and alphabets hp_lehninger2 k15, gbmr4
k10 and protein20 k5. It counts **pairs** whose lowest E is at most 10 (the test takes each
pair's minimum, `test_run_evalue.rs:263, 279, 286`). The calibrated reference is
`25 x 480/500 x 10 = 240`, so it treats E as the expected number of chance target pairs.
`region-length-scaled` gives 157/209/210 at E <= 10 and 9/35/34 at E <= 1, against 240 and 24.

## 3. Region CSV columns and meanings (release)

The 52 columns, in order (`search.rs:736-822`):
`query_name, query_md5, target_name, target_md5, containment, n_intersecting_hashes, ksize, scaled, moltype, remove_low_complexity, jaccard, max_containment, average_abund, median_abund, std_abund, containment_target_in_query, f_weighted_target_in_query, query_tfidf, coverage_score, mean_matched_kmer_freq, sum_matched_kmer_freq, query_expected_shared_kmers, query_enrichment, joint_kmer_freq, region_search_space, db_n_targets, db_n_kmers, run_n_queries, pr_same_from, region_start, region_end, region_subseq, target_start, target_end, target_subseq, moltype_seq, region_length, region_n_shared_kmers, region_expected_shared_kmers, region_enrichment, region_tfidf, region_mean_idf, region_n_mismatches, region_ka_bits, region_ka_evalue, region_n_chained, region_run_length, region_pr_same, region_run_evalue, region_run_evalue_midp, region_evalue, region_evalue_source`.

One row per region, and only for pairs that pass the filters; a pair with no region writes no
row. Rows are not ranked or capped.

- **Region span** is `region_length = region_end - region_start`, on the query, after extension
  and chaining. For a chain whose members shift diagonal, the target span
  (`target_end - target_start`) can differ.
- **Longest run L** is `region_run_length`. It is the longest stretch of agreeing positions on
  the region's diagonal (`search.rs:629-675`), measured before chaining; a chain takes its
  members' maximum. Here "agree" means the same class, or an ambiguous letter one of whose
  readings is that class (`aminoacid.rs:100-106`). In an exact search the region is the merged
  run of overlapping seed k-mers, so L can exceed k (a 17-mer region can merge to 19).
- **Agreeing count A** is **not written**. It is counted inside `region_pr_same_and_protein_share`
  as positions with byte-identical class symbols along the first diagonal
  (`search.rs:536-543`). An ambiguous letter counts toward L but not toward A. A is close to
  `region_length - region_n_mismatches`, but not equal when the region holds ambiguous letters
  or is a chain shifted across diagonals. alpha, B and w are not written either.
- **`region_pr_same`** is p under the run's rule (`pr_same_from` column), capped at 1. It is
  empty when the region lies outside a stored sequence, or the two proteins share no class.
  For chained rows it is counted again over the whole chain span (`search.rs:2591-2594`).
- **`region_run_evalue`** is the raw run E-value, `((1-p) m n + N (m-1) + n) p^L`
  (`evalue.rs:590-593`), with m the query's class-sequence length, n the database's residues
  (`index.total_residues()`, `search.rs:1934`) and N the number of targets. It is empty when p
  is empty or L = 0. It is never step-adjusted.
- **`region_run_evalue_midp`** is `E_run (1+p)/2`.
- **`region_ka_evalue`** is `K m n exp(-lambda S)`, with lambda the closed form at the region's
  own p times `r_database`, and `S = matches - C x mismatches` (`search.rs:179-187, 2556-2567`).
  It exists only when the search extends, has a K (stored for the same rule, `--ka-k`, or fitted
  at search time), and the region's p gives lambda > 0, which at C = 2 means p < 2/3. For a
  chain it is instead `P_sum x N targets` (`search.rs:3765`), from the members' lambdas
  computed before the chain's p was counted again.
- **`region_evalue_source`** is `ka`, `ka_chain` or `run_step` (`evalue.rs:559-570`), set in
  `choose_evalue` (`search.rs:1337-1344`): KA when present (`ka_chain` when `n_chained > 1`),
  else `run_step`, else empty.
- **`region_n_chained`** is 1 for a single region and 2 or more for a chain. `ka_chain` is a
  different statistic (a sum P-value over targets, with database size N x n_t instead of n), as
  `chain_regions`' doc says (`search.rs:3680-3687`). Keep it apart from `ka`.

## 4. Step factor

```rust
// evalue.rs:624-631 (defb2b0)
pub fn run_step_factor(pr_same: f64) -> f64 {
    debug_assert!(pr_same > 0.0, "pr_same must be positive, got {pr_same}");
    let one_minus = 1.0 - pr_same;
    if one_minus < 1e-12 { return 1.0; }
    one_minus / -pr_same.ln()
}
// evalue.rs:645-647: run_evalue_step(e_run, p) = e_run * run_step_factor(p)
```

Edge cases in a release build, where `debug_assert` is compiled out:

| p | f(p) |
|---|---|
| 0 | 1 / inf = 0.0 |
| 1, within 1e-12 of 1, or above 1 | 1.0 |
| NaN | NaN (NaN < 1e-12 is false) |
| below 0 | NaN |
| tiny, e.g. 1e-300 | `-ln` keeps every digit |

None of these can reach the factor from a search. p is always in (0, 1]: `pair_classes`
returns None when p <= 0 (`search.rs:439-441`), the region rules add positive pseudo-counts and
cap at 1, and a None p gives no run E-value. When `p^L` underflows to 0, the run E-value is 0.0
and so is `region_evalue`.

Near p = 1, `1 - p` is exact for p in [0.5, 1] and `ln p` is accurate to about 1 ulp, so the
factor is accurate until the 1e-12 cut-off. `-log1p(-(1-p))` would match to about 1e-16
relative error.

```python
import math
def run_step_factor(p):            # matches evalue.rs:624-631 in a release build
    one_minus = 1.0 - p
    if one_minus < 1e-12:          # NaN fails this test, as in Rust
        return 1.0
    if p == 0.0:
        return 0.0                 # Rust: 1 / inf
    if not p > 0.0:
        return float("nan")        # p < 0 or NaN
    return one_minus / -math.log(p)
def run_evalue(p, L, m, n, n_targets):        # evalue.rs:590-593
    return ((1 - p) * m * n + n_targets * (m - 1) + n) * p ** L
def run_evalue_step(e_run, p):                # evalue.rs:645-647
    return e_run * run_step_factor(p)
```

Fixtures from Rust tests (`evalue.rs:1070-1111`). The Python above reproduces every value
exactly (relative error 0):

| p | raw E | f(p) | step-adjusted E |
|---|---|---|---|
| 0.5 | — | 0.7213475204444817 | — |
| 0.25 | — | 0.5410106403333613 | — |
| 1.0 | — | 1.0 | — |
| 1 - 1e-13 | — | 1.0 | — |
| 0.999999 | — | 0.9999994999999166 | — |
| 0.0607 | — | 0.3352473829423904 | — |
| 1e-20 | — | 0.02171472409516259 | — |
| 1e-300 | — | 1/690.7755278982137 | — |
| 0.5 (L 16, m 300, n 3000, N 10) | 6.957855224609375 | 0.7213475204444817 | 5.019031613883655 |
| 0.25 (L 8, same m, n, N) | 10.391082763671875 | 0.5410106403333613 | 5.621686339731075 |

Two more pins can be used to check search output: CED-9 against BCL2's lowest `region_evalue`
of 4.45414370760387 (`run_step`, `search.rs` test `test_max_evalue_cuts_on_the_lowest_region_evalue`),
and ELN against FMN2 under `region-length-scaled`, with run E-value 337.38 and `region_evalue`
297.00 (PR 176 body).

## 5. Pr(same) rules

The release names are `region`, `region-scaled`, `region-database`, `pair` (alias `protein`) and
`region-length-scaled`, the default (`search.rs:353-385`).

- `pair`: `p = sum_c f_q,c f_t,c` over whole-protein class compositions (`search.rs:322-324, 436-454`).
- `region`: `p_region = 1 / (sum_c sqrt((a_c + alpha s_c)/(A + alpha)))^2`, capped at 1, where
  `s_c = f_q,c f_t,c / p_pair` (`search.rs:498-559`).
- `region-scaled`: `min(1, p_region x B)` (`search.rs:573-579`).
- `region-length-scaled`: `min(1, p_region x B^w)` with `w = alpha/(A+alpha)` (`search.rs:613-620`,
  which uses the `protein_share` returned at `:558`). This matches the spec's model.
- `region-database`: the database composition stands in for both proteins, with alpha =
  2 x the alphabet size (`search.rs:462-478`).
- `B = (sum_c sqrt(f_q,c f_t,c))^2` (`search.rs:450-452`).
- `alpha = PR_SAME_PSEUDOCOUNTS_PER_CLASS (2.0) x n_classes` (`search.rs:413, 546`).
  `n_classes` is the number of byte values c with `f_q,c x f_t,c > 0`, that is, classes present
  in both proteins (`search.rs:445-448`).
- Ambiguous letters: a letter the alphabet cannot merge (for example X, or B under sdm12) is
  stored as itself (`aminoacid.rs:84-93`). It therefore counts as its own "class" in both
  compositions, adds 2 to alpha when both proteins hold it, enters B, and counts toward A only
  when it meets the same letter. In p_pair and A it never agrees with a real class, but it does
  for L (see section 3).

What the rule changes:

- Seeding, candidate selection and extension do not depend on the rule (`search.rs:2468-2486`;
  extension uses only the penalty and give-up margin).
- Chaining does depend on it. A member's normalised score uses lambda at its own `pr_same`
  (`search.rs:3726-3731`), so the rule can change which regions merge, and so the row set and
  spans. The chain gate `ka_lambda` uses `p_pair` for every rule except `region-database`
  (`search.rs:2553-2556`).
- KA availability (lambda > 0 needs p < C/(1+C)) and the KA value depend on the rule.
- The KA fit depends on the rule: the index stores the rule (`index.rs:1783-1810`) and one fit
  per rule (`index.rs:76-84`). Searching with a rule other than the stored one ignores the
  stored K (`resolve_ka`, `search.rs:1835-1849` (doc) and following). Under the pipeline's `--ka-queries 0`, that
  means no KA at all, so every row becomes `run_step`.
- To compare rules with the same regions, rows have to be matched by coordinates, and chains
  either turned off or matched separately.

## 6. Filters that can remove candidates before output (release)

| Filter | Default | Where |
|---|---|---|
| Postings: the target must share k-mers with the query sketch (scaled sketch) | — | `search.rs:2263-2290` |
| `--min-shared-kmers` | 2 | `search.rs:2281, 2429` |
| `--threshold` (containment) | 0.0 | `search.rs:2282, 2429, 2460` |
| `--max-kmer-targets` (needs one rare shared k-mer) | off | `search.rs:2263, 2267` |
| `--max-shared-kmer-pvalue` | off | `search.rs:2277, 2283-2285` |
| `--seg-mask` drops seeds inside masked tracts | off | `search.rs:2468-2476` |
| Index built with `--remove-low-complexity` (homopolymer k-mers) | follows the index | — |
| A region shorter than k, or with no shared k-mer, is never made | — | `search.rs:2506-2514` |
| `--max-evalue` on the pair's lowest `region_evalue` (the mixed score) | 10 | `search.rs:2597-2602, 725-727` |

- The `--max-evalue` cut keeps or drops the whole pair. Once a pair passes, every one of its
  regions is written, including regions with E above the cut or no E at all.
- `inf` is accepted and also keeps pairs with no E-value. `0`, negative values and NaN are
  refused at argument parsing.
- There is no top-N, no best-region-only output and no truncation: `sort_results` only orders
  rows (`search.rs:1530`).
- Pipeline-side filters, outside kmerseek: `--min_seed_bits 15` drops (alphabet, k) settings,
  and `collapse_pairs.awk` reduces rows to pairs.

## 7. What one E-value predicts

- **Run E-value:** the expected number of chance runs of at least L agreeing positions between
  this query and the whole database, under independent positions with match chance p. Runs are
  counted at their start, the start of every diagonal included (`evalue.rs:572-589`). Search
  space is m (query class-sequence length) x n (database residues, counted when the index was
  built), plus N(m-1) + n diagonal starts. There is no edge correction, and the count is slightly
  high by design.
- **KA E-value:** the expected number of chance ungapped local alignments (HSPs) scoring at least
  S, for this query against the database: `K m n e^{-lambda S}`, with n the database's residues
  and no length adjustment. K and `r_database` are fitted per index, scoring setting and rule.
- **`ka_chain`:** a sum P-value times N targets.
- **None of these counts distinct targets.** A target can carry several regions, and the
  repo's own decoy test and validation count pairs at each pair's minimum E. That treats E as
  if it counted pairs, which is close only when chance multi-region pairs are rare.
- **Step factor:** `run_step` makes the run E-value calibrated **on average over where a cut
  falls within one discrete step** (`evalue.rs:612-623`). It is not calibrated at every cutoff
  or for every set of proteins.

## Could not verify

- Whether the final `0.6.0` image (`sha256:9f804041...`) contains python3/polars, as the
  `-py` RC1 image does. It is not on Sherlock, so its `--help` was not run there. The
  release's CLI defaults above come from source.
- The RC1 `-py` image's build recipe (`../qfo-pfam-region-benchmark/Dockerfile`, per the
  Makefile comment), beyond its revision label.
- Whether any v060 SCOPe40 pair would have been kept by the release default (E <= 10) but
  dropped by RC1's Poisson OR-filter, or the reverse. The per-region Poisson columns were not
  kept, so this needs a rerun.
- Numbers quoted from PR bodies and docs (decoy counts, DSPP 3.3/3.9, elastin) were not rerun:
  running kmerseek was out of scope.
- The `.img` file sha256 is of the local Apptainer conversion; the registry digest comes from
  the image's own label and matches the Docker Hub listing.
- `docs/release-0.6.0-review.md` and PRs 174/177/179 were read only through their titles, diff
  stats and code, not their full bodies.
