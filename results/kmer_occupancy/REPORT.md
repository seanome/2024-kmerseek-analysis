# k-mer occupancy and nullomers for kmerseek's 24 alphabets

Occupancy: the share of possible k-mers that appear in the database. Nullomers: possible k-mers that never appear in the database. The literature uses "nullomers" for DNA and "nullpeptides" for proteins; here the word is used for k-mers in any alphabet. An alphabet with `a` letters has `a^k` possible k-mers. A window is k residues in a row inside one protein, all among the 20 standard amino acids; windows never cross two proteins, and any window holding B, J, O, U, X, Z, `*` or another non-standard character is skipped, so it adds nothing to n_windows or to the observed k-mers.

`k_first_nullomer` is the smallest k with at least one nullomer. `k_half_occupancy` is the smallest k where fewer than half of the possible k-mers appear. Values ending in `_random` come from a random-letters model, not from counting: letters drawn independently with the alphabet's letter shares in the same database, in as many independent windows as the database has. `k_first_nullomer_random` is the smallest k where the model expects at least one nullomer; `k_half_occupancy_random` is the smallest k where the model's expected occupancy is below 0.5. These are model definitions, not the measured ones.

Figures: [first nullomer and half occupancy](../../figures/kmer_occupancy_first_nullomer_and_half.png), [occupancy curves](../../figures/kmer_occupancy_curves.png).

## 1. Checklist

| Step | Status |
|---|---|
| Counter crate `tools/kmer_occupancy` (windows, count, expected); cargo test and clippy clean | done |
| Brute-force checks: C1, C2 and random proteins with 2, 20 letters (cargo + pytest) | done |
| Stage A: Swiss-Prot and human, all 24 alphabets, on the laptop | done |
| Merge tables, checks C3 to C7 | done |
| Figures and captions | done |
| Stage B: UniRef50, UniRef90, UniRef100 on Sherlock | jobs written, not run |

## 2. Summary table

Measured values first, model values (`_random`) after. NA: not reached within the k range counted.

| Database | Alphabet | Letters | k_first_nullomer | k_half_occupancy | k_first_nullomer_random | k_half_occupancy_random | k_max | n_windows at k = 1 |
|---|---|---|---|---|---|---|---|---|
| human | protein20 | 20 | 4 | 6 | 4 | 6 | 6 | 11,456,316 |
| human | massspec18 | 18 | 4 | 6 | 4 | 6 | 6 | 11,456,316 |
| human | uniprot18 | 18 | 4 | 6 | 4 | 6 | 6 | 11,456,316 |
| human | hsdm17 | 17 | 4 | 6 | 4 | 6 | 6 | 11,456,316 |
| human | wass14 | 14 | 5 | 6 | 5 | 7 | 7 | 11,456,316 |
| human | mmseqs12 | 12 | 4 | 7 | 4 | 7 | 7 | 11,456,316 |
| human | sdm12 | 12 | 4 | 6 | 4 | 6 | 7 | 11,456,316 |
| human | funcgroups8 | 8 | 6 | 8 | 5 | 8 | 9 | 11,456,316 |
| human | gbmr7 | 7 | 5 | 7 | 5 | 7 | 9 | 11,456,316 |
| human | dayhoff6 | 6 | 5 | 9 | 5 | 9 | 10 | 11,456,316 |
| human | aro_hyd_arg_chg_pol5 | 5 | 6 | 10 | 6 | 9 | 11 | 11,456,316 |
| human | wwmj5 | 5 | 8 | 10 | 7 | 10 | 11 | 11,456,316 |
| human | aro_hyd_chg_pol4 | 4 | 7 | 11 | 7 | 11 | 13 | 11,456,316 |
| human | gbmr4 | 4 | 7 | 10 | 6 | 10 | 13 | 11,456,316 |
| human | polarity4 | 4 | 8 | 11 | 8 | 11 | 13 | 11,456,316 |
| human | hp_lehninger_hpc3 | 3 | 7 | 11 | 5 | 10 | 16 | 11,456,316 |
| human | hp_pbotc_1st_ed_hpc3 | 3 | 7 | 11 | 5 | 10 | 16 | 11,456,316 |
| human | cys2 | 2 | 8 | 12 | 5 | 10 | 25 | 11,456,316 |
| human | hp_kyte_doolittle2 | 2 | 18 | 23 | 16 | 23 | 25 | 11,456,316 |
| human | hp_lehninger2 | 2 | 19 | 24 | 20 | 24 | 25 | 11,456,316 |
| human | hp_lehninger_c_nonpolar2 | 2 | 20 | 24 | 20 | 24 | 25 | 11,456,316 |
| human | hp_pbotc_1st_ed2 | 2 | 19 | 24 | 19 | 24 | 25 | 11,456,316 |
| human | hp_thomas_dill2 | 2 | 18 | 24 | 17 | 24 | 25 | 11,456,316 |
| human | hp_thomas_dill_no_c2 | 2 | 18 | 23 | 16 | 23 | 25 | 11,456,316 |
| swissprot | protein20 | 20 | 4 | 7 | 5 | 7 | 7 | 209,008,777 |
| swissprot | massspec18 | 18 | 5 | 7 | 5 | 7 | 7 | 209,008,777 |
| swissprot | uniprot18 | 18 | 4 | 7 | 5 | 7 | 7 | 209,008,777 |
| swissprot | hsdm17 | 17 | 4 | 7 | 5 | 7 | 8 | 209,008,777 |
| swissprot | wass14 | 14 | 5 | 7 | 5 | 8 | 8 | 209,008,777 |
| swissprot | mmseqs12 | 12 | 5 | 7 | 5 | 8 | 8 | 209,008,777 |
| swissprot | sdm12 | 12 | 5 | 7 | 5 | 7 | 8 | 209,008,777 |
| swissprot | funcgroups8 | 8 | 6 | 9 | 6 | 9 | 10 | 209,008,777 |
| swissprot | gbmr7 | 7 | 6 | 8 | 6 | 8 | 11 | 209,008,777 |
| swissprot | dayhoff6 | 6 | 6 | 9 | 5 | 10 | 12 | 209,008,777 |
| swissprot | aro_hyd_arg_chg_pol5 | 5 | 7 | 11 | 7 | 11 | 13 | 209,008,777 |
| swissprot | wwmj5 | 5 | 9 | 12 | 9 | 12 | 13 | 209,008,777 |
| swissprot | aro_hyd_chg_pol4 | 4 | 8 | 13 | 8 | 13 | 15 | 209,008,777 |
| swissprot | gbmr4 | 4 | 7 | 11 | 7 | 11 | 15 | 209,008,777 |
| swissprot | polarity4 | 4 | 9 | 13 | 9 | 13 | 15 | 209,008,777 |
| swissprot | hp_lehninger_hpc3 | 3 | 7 | 12 | 5 | 11 | 19 | 209,008,777 |
| swissprot | hp_pbotc_1st_ed_hpc3 | 3 | 7 | 12 | 5 | 11 | 19 | 209,008,777 |
| swissprot | cys2 | 2 | 9 | 13 | 6 | 10 | 29 | 209,008,777 |
| swissprot | hp_kyte_doolittle2 | 2 | 20 | 27 | 20 | 28 | 29 | 209,008,777 |
| swissprot | hp_lehninger2 | 2 | 23 | 28 | 23 | 29 | 29 | 209,008,777 |
| swissprot | hp_lehninger_c_nonpolar2 | 2 | 22 | 28 | 23 | 28 | 29 | 209,008,777 |
| swissprot | hp_pbotc_1st_ed2 | 2 | 22 | 28 | 23 | 29 | 29 | 209,008,777 |
| swissprot | hp_thomas_dill2 | 2 | 21 | 27 | 21 | 28 | 29 | 209,008,777 |
| swissprot | hp_thomas_dill_no_c2 | 2 | 21 | 27 | 21 | 28 | 29 | 209,008,777 |

## 3. What the table shows, with hp_lehninger2 as the example

- **Human (UniProt UP000005640, 2026_03).** Every possible k-mer appears up to k = 18. At k = 24 fewer than half appear. The random-letters model gives 19 and 24.
- **Swiss-Prot (2026_03).** Every possible k-mer appears up to k = 22. At k = 28 fewer than half appear. The random-letters model gives 22 and 29.

## 4. Measured minus model occupancy at the measured k_half_occupancy

Negative: fewer k-mers appear than random letters would give at the same number of windows.

| Database | Alphabet | k | Measured occupancy | Model occupancy | Measured minus model |
|---|---|---|---|---|---|
| human | protein20 | 6 | 0.1242 | 0.1433 | -0.0191 |
| human | massspec18 | 6 | 0.1805 | 0.2062 | -0.0257 |
| human | uniprot18 | 6 | 0.1846 | 0.2075 | -0.0229 |
| human | hsdm17 | 6 | 0.1905 | 0.2159 | -0.0254 |
| human | wass14 | 6 | 0.4766 | 0.5193 | -0.0427 |
| human | mmseqs12 | 7 | 0.1462 | 0.1666 | -0.0204 |
| human | sdm12 | 6 | 0.4372 | 0.4632 | -0.0261 |
| human | funcgroups8 | 8 | 0.2380 | 0.2610 | -0.0230 |
| human | gbmr7 | 7 | 0.4814 | 0.4471 | +0.0343 |
| human | dayhoff6 | 9 | 0.2429 | 0.2573 | -0.0144 |
| human | aro_hyd_arg_chg_pol5 | 10 | 0.2371 | 0.2426 | -0.0055 |
| human | wwmj5 | 10 | 0.4092 | 0.4421 | -0.0329 |
| human | aro_hyd_chg_pol4 | 11 | 0.4577 | 0.4668 | -0.0092 |
| human | gbmr4 | 10 | 0.4389 | 0.3604 | +0.0785 |
| human | polarity4 | 11 | 0.4746 | 0.4609 | +0.0137 |
| human | hp_lehninger_hpc3 | 11 | 0.3998 | 0.3246 | +0.0752 |
| human | hp_pbotc_1st_ed_hpc3 | 11 | 0.3882 | 0.3228 | +0.0654 |
| human | cys2 | 12 | 0.4072 | 0.1968 | +0.2105 |
| human | hp_kyte_doolittle2 | 23 | 0.4334 | 0.4422 | -0.0088 |
| human | hp_lehninger2 | 24 | 0.4346 | 0.4803 | -0.0457 |
| human | hp_lehninger_c_nonpolar2 | 24 | 0.4301 | 0.4757 | -0.0456 |
| human | hp_pbotc_1st_ed2 | 24 | 0.4171 | 0.4592 | -0.0421 |
| human | hp_thomas_dill2 | 24 | 0.3430 | 0.3706 | -0.0276 |
| human | hp_thomas_dill_no_c2 | 23 | 0.4732 | 0.4843 | -0.0111 |
| swissprot | protein20 | 7 | 0.0701 | 0.1276 | -0.0575 |
| swissprot | massspec18 | 7 | 0.1113 | 0.1881 | -0.0768 |
| swissprot | uniprot18 | 7 | 0.1217 | 0.2049 | -0.0832 |
| swissprot | hsdm17 | 7 | 0.1177 | 0.1887 | -0.0710 |
| swissprot | wass14 | 7 | 0.3683 | 0.5060 | -0.1376 |
| swissprot | mmseqs12 | 7 | 0.4236 | 0.5349 | -0.1113 |
| swissprot | sdm12 | 7 | 0.3424 | 0.4400 | -0.0977 |
| swissprot | funcgroups8 | 9 | 0.2316 | 0.3182 | -0.0866 |
| swissprot | gbmr7 | 8 | 0.4207 | 0.4349 | -0.0141 |
| swissprot | dayhoff6 | 9 | 0.4975 | 0.5527 | -0.0552 |
| swissprot | aro_hyd_arg_chg_pol5 | 11 | 0.3108 | 0.3939 | -0.0831 |
| swissprot | wwmj5 | 12 | 0.2204 | 0.3391 | -0.1187 |
| swissprot | aro_hyd_chg_pol4 | 13 | 0.3616 | 0.4695 | -0.1078 |
| swissprot | gbmr4 | 11 | 0.4348 | 0.4382 | -0.0034 |
| swissprot | polarity4 | 13 | 0.3313 | 0.4056 | -0.0743 |
| swissprot | hp_lehninger_hpc3 | 12 | 0.4055 | 0.3147 | +0.0908 |
| swissprot | hp_pbotc_1st_ed_hpc3 | 12 | 0.3880 | 0.3146 | +0.0733 |
| swissprot | cys2 | 13 | 0.4091 | 0.1476 | +0.2614 |
| swissprot | hp_kyte_doolittle2 | 27 | 0.3581 | 0.5201 | -0.1620 |
| swissprot | hp_lehninger2 | 28 | 0.3156 | 0.5026 | -0.1870 |
| swissprot | hp_lehninger_c_nonpolar2 | 28 | 0.3100 | 0.4893 | -0.1793 |
| swissprot | hp_pbotc_1st_ed2 | 28 | 0.3047 | 0.5019 | -0.1972 |
| swissprot | hp_thomas_dill2 | 27 | 0.4268 | 0.6382 | -0.2114 |
| swissprot | hp_thomas_dill_no_c2 | 27 | 0.4025 | 0.5988 | -0.1963 |

## 5. UniRef50 against UniRef90 against UniRef100

Not computed yet: uniref50, uniref90, uniref100 have no results. The Sherlock jobs are in `tools/kmer_occupancy/sherlock/` and `scripts/kmer_occupancy_sherlock.py`.

## 6. Checks

| Check | What | Status | Detail |
|---|---|---|---|
| C1 | Hand example MKVLA + MKVXLA, hp_lehninger2, k = 2: 7 windows, 3 observed, 1 nullomer | pass | cargo test `c1_hand_example` |
| C2 | First 2,000 Swiss-Prot records: Python set count equals Rust count (protein20 k 1-3, hp_lehninger2 k 5, 10, 15, dayhoff6 k 3, 5, 7) | pass | pytest `test_c2_first_2000_swissprot_records` |
| C3 | all | pass | 0 of 739 rows break it |
| C4 | all | pass | 0 rises: [] |
| C5 | all | pass | 0 (database, k) pairs differ |
| C6 | swissprot | pass | n_observed = 20 |
| C7 | swissprot | pass | 20 counts vs origin/codex/all-alphabet-figure:tables/swissprot_2026_03_residue_counts.csv; differences: none |
| M1-M5 | Random-letters model tests in cargo; also a Python sum over every one of the a^k k-mers matches | pass | cargo tests `m1`-`m4_m5`; pytest `test_expected_matches_sum_over_every_kmer` |

Also tested: random proteins with lower case and non-standard residues, 2- and 20-letter alphabets, every counted k, against a plain set count (cargo and pytest); an X-rich protein where n_observed must stay at or below 2^k; a mutated counter (no reset at a non-standard residue) fails the tests.

## 7. The old "negative space" figure

The figure "How much of HP space is negative space? (hp alphabet, Swiss-Prot)" is made in `notebooks/24-kmer-frequency-spectra-across-alphabets-ksizes.ipynb` (on main). Its `unique_kmers` is read from the header of the `kmerseek index --kmer-stats-out` histogram files, which use sourmash's `hp` encoding. That encoding turns any residue outside its table into the letter X (`aa_to_hp` returns `b'X'` for an unknown residue, sourmash 0.20.0 `src/encodings.rs`). So the count is over three symbols, h, p and X, and can pass 2^k; at k = 15 the notebook prints 72,543 against 32,768. The plan of 2026-12-19 counted 42,491 distinct k = 15 k-mers holding X in the notebook's Swiss-Prot copy, which explains most of the excess; that count was not re-run here. The notebook was not edited. The counter here skips every window with a non-standard residue, and a test (`test_x_rich_protein_never_exceeds_a_to_k`) checks n_observed stays at or below 2^k.

## 8. Caveats, and which way each pushes

- Related and duplicated proteins lower n_observed below what the same number of unrelated windows would give. This pushes the measured line below the model's.
- Overlapping windows are not independent, and letters in proteins are not drawn independently. The model assumes both; how far that moves the model line was not measured.
- The measured line is not always below the model. Alphabets where measured occupancy exceeds the model by more than 0.05 at some k (largest gap in brackets): human: cys2 (+0.36), gbmr4 (+0.14), hp_lehninger_hpc3 (+0.12), hp_pbotc_1st_ed_hpc3 (+0.12); swissprot: cys2 (+0.44), gbmr4 (+0.07), hp_lehninger_hpc3 (+0.17), hp_pbotc_1st_ed_hpc3 (+0.16). Each of these has a letter that is one rare residue on its own (C, or G and P in gbmr4). If that residue clusters inside proteins, k-mers with several copies of it are seen more often than independent letters would allow. This explanation was not tested here.
- A nullomer is not shown to be forbidden by biology. A k-mer can be absent because the database is too small; section 4 shows how far each alphabet is from the model.
- The k values belong to an (alphabet, database) pair, not to the alphabet alone: a larger database fills more of the space.
- The model is a reference line, not a test of protein function.

## 9. Not computed, and why

- uniref50, uniref90, uniref100: Sherlock jobs written, not run. UniRef 2026_04 FASTAs exist on Sherlock only under `$GROUP_SCRATCH`, which this work does not read; the fetch job downloads them again into `$SCRATCH` and checks the md5 against the values PR 257 recorded.
- NA values in the summary for the databases counted: 0.
- Rows where the model was not computed (`too_many_count_vectors`): 0.
- The multi-pass fallback for large k was not needed and not written: every planned UniRef job fits one node (hsdm17 on UniRef100 goes to the bigmem partition).

## Run details

- `rustc 1.89.0 (29483883e 2025-08-04)`; Cargo.lock committed in `tools/kmer_occupancy/`.
- human: 24 count runs, 3 s in total on 8 threads; median 1.17e+07 residues per second per thread (reading the gzip FASTA on one thread is included); largest bitmaps 0.02 GiB.
- swissprot: 24 count runs, 46 s in total on 8 threads; median 1.66e+07 residues per second per thread (reading the gzip FASTA on one thread is included); largest bitmaps 0.86 GiB.
- Inputs: `results/kmer_occupancy/raw/<database>/input.tsv` (path, sha256, bytes). The sha256 values equal those PR 257 recorded for the Sherlock copies. The 24 alphabets are `tools/kmer_occupancy/alphabets_24.tsv`, copied from PR 248's `tables/suppfig1_24_values.csv`.
