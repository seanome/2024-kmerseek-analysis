# Supplementary Figure 3, panels a and b (UniRef50 2026_04)

![SF3a](../../figures/sf3a_bits_per_letter.png)

![SF3b](../../figures/sf3b_kmer_length.png)

Panels c and d are drawn by `scripts/plot_sf3cd.py` into `figures/sf3cd_seed_lengths_runs.*`;
facts are in `figures/sf3cd_notes.md`.

| File | What it holds |
|---|---|
| `figures/sf3a_bits_per_letter.{pdf,png,svg}` | SF3a: bits per letter of protein20, dayhoff6, HP (hp_lehninger2) and cys2 in five databases |
| `figures/sf3a_bits_per_letter_all24.{pdf,png,svg}` | the same design for all 24 kmerseek v0.6.0 alphabets |
| `tables/sf3a_bits_per_letter.tsv` | every SF3a value, all 24 alphabets x 5 databases, unrounded, with the spread over the UniRef50 value |
| `figures/sf3b_kmer_length.{pdf,png,svg}` | SF3b: the k-mer length at which each alphabet carries as many bits as 7 protein20 letters |
| `tables/sf3b_kmer_length.tsv` | SF3b: bits per letter, reference, k_equal, the first whole k (k_first) and the printed values |

Both scripts read `docs/figure1b/bits_per_letter_all_alphabets.tsv` from PR 257
(commit 7056544). Rebuild from the repo root, on the laptop (seconds):

    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python -I scripts/plot_sf3a.py
    /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python -I scripts/plot_sf3b.py

## Older files named "SF3"

These files were made before the paper's supplementary figures were numbered. Their
"SF3" label is retired and does not refer to the paper's SF3. They keep their names
because notebooks link to them.

- `figures/292/sf3_decision_time_N400.{pdf,png,svg}`
- `figures/295_SF3_methods_run_swissprot_2026_03.{pdf,png,svg}`
- `figures/298_SF3_selection_mean_reach_vs_random_share_swissprot_2026_03.{pdf,png,svg}`
- `figures/345/345_SF3_real_over_synthetic_shared_words_hp30_protein7_qfo2020_04.{pdf,png,svg}`
- `figures/345/345_SF3b_chance_shared_words_vs_synthetic_real_hp30_qfo2020_04.{pdf,png,svg}`
- `figures/347_SF3_example_groups_pten_vamp_seq.{pdf,png,svg}`
- `figures/356/356_sf3_landing_by_exon_disorder_midi_plus.{pdf,png,svg}`
- `figures/356/pilot/356_sf3_landing_by_exon_disorder_midi_plus.{pdf,png,svg}`
