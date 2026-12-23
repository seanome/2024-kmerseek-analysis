# SF3c and SF3d: facts for the caption

Figure: `figures/sf3cd_seed_lengths_runs.{pdf,png,svg}`. Script: `scripts/plot_sf3cd.py`.
Every drawn value is in `figures/sf3cd_seed_lengths_runs_values.tsv`, read from
`tables/suppfig1_24_values.csv` as merged in PR 269 (PR 248's final table, in which all 24
alphabets have a predicted diamond). Nothing was recomputed.

The k-sizes in panel c follow an earlier rule, from seed counts and k*. The current k-sizes to
test come from which k-mers occur in human and UniRef50. They are in
`tables/ksizes_to_test_24_alphabets.tsv` and are drawn in Supplementary Fig. 1d. The two agree
for wass14 only. `tables/274_ksizes_to_test_per_alphabet_human_swissprot.csv` (notebook 274,
19 alphabets) also follows an earlier rule; `scripts/build_leaderboard_alphabets.py` and
notebooks 230 and 275 use it.

The k axis of panel c is spaced by ratio: 5 to 20 takes as much room as 20 to 80.

## k*

- k* = ceil(log2(N) / B).
- N is the number of standard residues in Swiss-Prot: 209,008,777 (Swiss-Prot 2026_03,
  `standard_residues` in `docs/figure1b/database_manifest.tsv`, the same number as the sum
  of `tables/swissprot_2026_03_residue_counts.csv`).
- B is the chance-match bits per letter: B = -log2(sum of squared class shares), with
  class shares from Swiss-Prot 2026_03.
- The k* values drawn are the Swiss-Prot values in the csv (decision D7: keep Swiss-Prot).
  The same k* under UniRef50 2026_04 is in `tables/kstar_swissprot_vs_uniref50.tsv` and is
  not drawn.

## Marks

| Mark | Panel | Meaning |
|---|---|---|
| light grey square | c | one k-size to test, from k_min (the lower of the two diamonds) to k_max |
| number in "# k-sizes" | c | count of the grey squares in that row |
| purple filled diamond | c | k at which a seed is shared by about 100 proteins, measured in the human proteome |
| dark grey open diamond | c | the same k, predicted from Swiss-Prot chance-match bits |
| coral filled dot | c | k*: one chance match expected in Swiss-Prot |
| coral open ring | c | k_max: k*, with chance-match bits measured in the human proteome |
| purple filled dot | d | share of aligned pairs with a run of at least that row's k* |
| purple line | d | Wilson 95% interval of that share |
| number right of the line | d | that share, in % |
| dash (—) | c | value unavailable (no human-proteome measurement) |
| pale grey horizontal line | d | row guide only |

A run is a stretch of aligned columns in a row, with no gap, where both sequences have
the same class.

## Pairs (panel d)

Pfam-A 38.2 seed alignments, more than 20% and at most 30% identity, n = 37,085 pairs
(`pfam_n_pairs`). Each alphabet is compared at its own k*.
The Wilson 95% interval treats each of the 37,085 pairs as an independent sample.
Pairs from one Pfam family share sequences, so the interval is narrower than one that
resamples whole families would be.
