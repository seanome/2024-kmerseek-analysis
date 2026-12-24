# k-mer occupancy and nullpeptides for kmerseek's 24 alphabets

A k-mer is a run of k letters. Occupancy: the share of possible k-mers that appear in the database. Nullpeptides: possible k-mers that never appear in the database. Georgakopoulos-Soares and others (2021, doi:10.1186/s13059-021-02459-z) use this word for proteins and "nullomer" for DNA; some papers say "nullomer" for proteins too. Here "nullpeptide" is used for k-mers in any alphabet, also when a letter stands for a group of amino acids. An alphabet sorts the 20 standard amino acids into groups and writes every residue as the letter of its group. hp_lehninger2, for example, has two letters: hydrophobic (AFGILMPVWY) and polar (CDEHKNQRST). The groups of every alphabet are in `tools/kmer_occupancy/alphabets_24.tsv`. An alphabet with `a` letters has `a^k` possible k-mers. A window is k residues in a row inside one protein, all among the 20 standard amino acids; windows never cross two proteins, and any window holding B, J, O, U, X, Z, `*` or another non-standard character is skipped, so it adds nothing to n_windows or to the observed k-mers.

`n_windows` is the number of windows in the database at one k. `n_observed` is the number of different k-mers seen in them. `k_max` is the largest k counted: the first k where the database has fewer windows than half of the possible k-mers, so that occupancy must be below half there, or an earlier k if the memory limit was reached.

`k_first_nullpeptide` is the smallest k with at least one nullpeptide. `k_half_occupancy` is the smallest k where fewer than half of the possible k-mers appear. Values ending in `_random` come from a random-letters model, not from counting: letters drawn independently with the alphabet's letter shares (the fraction of the residues that each letter covers) in the same database, in as many independent windows as the database has. `k_first_nullpeptide_random` is the smallest k where the model expects at least one nullpeptide; `k_half_occupancy_random` is the smallest k where the model's expected occupancy is below 0.5. These are model definitions, not the measured ones.

Figures: [Human, Swiss-Prot and UniRef50 in one plot](../../figures/kmer_occupancy_compare_databases.png), [first nullpeptide and half occupancy](../../figures/kmer_occupancy_first_nullpeptide_and_half.png), [occupancy curves](../../figures/kmer_occupancy_curves.png).

## 1. Checklist

| Step | Status |
|---|---|
| Counter crate `tools/kmer_occupancy` (windows, count, expected); cargo test and clippy clean | done; run by hand, status not read from a file |
| Brute-force checks: C1, C2 and random proteins with 2, 20 letters (cargo + pytest) | done; run by hand, status not read from a file |
| Counts of Swiss-Prot and human, all 24 alphabets | done |
| Merge tables, checks C3 to C10 | done |
| Figures | drawn; this script does not check that they are newer than the tables |
| Counts of UniRef50, UniRef90 and UniRef100, all 24 alphabets | done |

## 2. Summary table

Measured values first, model values (`_random`) after. NA: not reached within the k range counted.

| Database | Alphabet | Letters | k_first_nullpeptide | k_half_occupancy | k_first_nullpeptide_random | k_half_occupancy_random | k_max | n_windows at k = 1 |
|---|---|---|---|---|---|---|---|---|
| human | protein20 | 20 | 4 | 6 | 4 | 6 | 6 | 11,455,041 |
| human | massspec18 | 18 | 4 | 6 | 4 | 6 | 6 | 11,455,041 |
| human | uniprot18 | 18 | 4 | 6 | 4 | 6 | 6 | 11,455,041 |
| human | hsdm17 | 17 | 4 | 6 | 4 | 6 | 6 | 11,455,041 |
| human | wass14 | 14 | 5 | 6 | 5 | 7 | 7 | 11,455,041 |
| human | mmseqs12 | 12 | 4 | 7 | 4 | 7 | 7 | 11,455,041 |
| human | sdm12 | 12 | 4 | 6 | 4 | 6 | 7 | 11,455,041 |
| human | funcgroups8 | 8 | 6 | 8 | 5 | 8 | 9 | 11,455,041 |
| human | gbmr7 | 7 | 5 | 7 | 5 | 7 | 9 | 11,455,041 |
| human | dayhoff6 | 6 | 5 | 9 | 5 | 9 | 10 | 11,455,041 |
| human | aro_hyd_arg_chg_pol5 | 5 | 6 | 10 | 6 | 9 | 11 | 11,455,041 |
| human | wwmj5 | 5 | 8 | 10 | 7 | 10 | 11 | 11,455,041 |
| human | aro_hyd_chg_pol4 | 4 | 7 | 11 | 7 | 11 | 13 | 11,455,041 |
| human | gbmr4 | 4 | 7 | 10 | 6 | 10 | 13 | 11,455,041 |
| human | polarity4 | 4 | 8 | 11 | 8 | 11 | 13 | 11,455,041 |
| human | hp_lehninger_hpc3 | 3 | 7 | 11 | 5 | 10 | 16 | 11,455,041 |
| human | hp_pbotc_1st_ed_hpc3 | 3 | 7 | 11 | 5 | 10 | 16 | 11,455,041 |
| human | cys2 | 2 | 8 | 12 | 5 | 10 | 25 | 11,455,041 |
| human | hp_kyte_doolittle2 | 2 | 18 | 23 | 16 | 23 | 25 | 11,455,041 |
| human | hp_lehninger2 | 2 | 19 | 24 | 20 | 24 | 25 | 11,455,041 |
| human | hp_lehninger_c_nonpolar2 | 2 | 20 | 24 | 20 | 24 | 25 | 11,455,041 |
| human | hp_pbotc_1st_ed2 | 2 | 19 | 24 | 19 | 24 | 25 | 11,455,041 |
| human | hp_thomas_dill2 | 2 | 18 | 24 | 17 | 24 | 25 | 11,455,041 |
| human | hp_thomas_dill_no_c2 | 2 | 18 | 23 | 16 | 23 | 25 | 11,455,041 |
| swissprot | protein20 | 20 | 4 | 7 | 5 | 7 | 7 | 209,193,658 |
| swissprot | massspec18 | 18 | 5 | 7 | 5 | 7 | 7 | 209,193,658 |
| swissprot | uniprot18 | 18 | 4 | 7 | 5 | 7 | 7 | 209,193,658 |
| swissprot | hsdm17 | 17 | 4 | 7 | 5 | 7 | 8 | 209,193,658 |
| swissprot | wass14 | 14 | 5 | 7 | 5 | 8 | 8 | 209,193,658 |
| swissprot | mmseqs12 | 12 | 5 | 7 | 5 | 8 | 8 | 209,193,658 |
| swissprot | sdm12 | 12 | 5 | 7 | 5 | 7 | 8 | 209,193,658 |
| swissprot | funcgroups8 | 8 | 6 | 9 | 6 | 9 | 10 | 209,193,658 |
| swissprot | gbmr7 | 7 | 6 | 8 | 6 | 8 | 11 | 209,193,658 |
| swissprot | dayhoff6 | 6 | 6 | 9 | 5 | 10 | 12 | 209,193,658 |
| swissprot | aro_hyd_arg_chg_pol5 | 5 | 7 | 11 | 7 | 11 | 13 | 209,193,658 |
| swissprot | wwmj5 | 5 | 9 | 12 | 9 | 12 | 13 | 209,193,658 |
| swissprot | aro_hyd_chg_pol4 | 4 | 8 | 13 | 8 | 13 | 15 | 209,193,658 |
| swissprot | gbmr4 | 4 | 7 | 11 | 7 | 11 | 15 | 209,193,658 |
| swissprot | polarity4 | 4 | 9 | 13 | 9 | 13 | 15 | 209,193,658 |
| swissprot | hp_lehninger_hpc3 | 3 | 7 | 12 | 5 | 11 | 19 | 209,193,658 |
| swissprot | hp_pbotc_1st_ed_hpc3 | 3 | 7 | 12 | 5 | 11 | 19 | 209,193,658 |
| swissprot | cys2 | 2 | 9 | 13 | 6 | 10 | 29 | 209,193,658 |
| swissprot | hp_kyte_doolittle2 | 2 | 20 | 27 | 20 | 28 | 29 | 209,193,658 |
| swissprot | hp_lehninger2 | 2 | 23 | 28 | 23 | 29 | 29 | 209,193,658 |
| swissprot | hp_lehninger_c_nonpolar2 | 2 | 22 | 28 | 23 | 28 | 29 | 209,193,658 |
| swissprot | hp_pbotc_1st_ed2 | 2 | 22 | 28 | 23 | 29 | 29 | 209,193,658 |
| swissprot | hp_thomas_dill2 | 2 | 21 | 27 | 21 | 28 | 29 | 209,193,658 |
| swissprot | hp_thomas_dill_no_c2 | 2 | 21 | 27 | 21 | 28 | 29 | 209,193,658 |
| uniref50 | protein20 | 20 | 6 | 8 | 6 | 8 | 8 | 12,724,096,345 |
| uniref50 | massspec18 | 18 | 6 | 8 | 6 | 8 | 9 | 12,724,096,345 |
| uniref50 | uniprot18 | 18 | 6 | 8 | 6 | 8 | 9 | 12,724,096,345 |
| uniref50 | hsdm17 | 17 | 6 | 8 | 6 | 8 | 9 | 12,724,096,345 |
| uniref50 | wass14 | 14 | 6 | 9 | 6 | 9 | 10 | 12,724,096,345 |
| uniref50 | mmseqs12 | 12 | 6 | 9 | 6 | 9 | 10 | 12,724,096,345 |
| uniref50 | sdm12 | 12 | 6 | 9 | 6 | 9 | 10 | 12,724,096,345 |
| uniref50 | funcgroups8 | 8 | 8 | 11 | 7 | 11 | 12 | 12,724,096,345 |
| uniref50 | gbmr7 | 7 | 8 | 10 | 7 | 10 | 13 | 12,724,096,345 |
| uniref50 | dayhoff6 | 6 | 8 | 12 | 6 | 12 | 14 | 12,724,096,345 |
| uniref50 | aro_hyd_arg_chg_pol5 | 5 | 9 | 13 | 8 | 13 | 15 | 12,724,096,345 |
| uniref50 | wwmj5 | 5 | 11 | 14 | 10 | 14 | 15 | 12,724,096,345 |
| uniref50 | aro_hyd_chg_pol4 | 4 | 11 | 16 | 10 | 16 | 18 | 12,724,096,345 |
| uniref50 | gbmr4 | 4 | 10 | 14 | 8 | 13 | 18 | 12,724,096,345 |
| uniref50 | polarity4 | 4 | 12 | 16 | 11 | 16 | 18 | 12,724,096,345 |
| uniref50 | hp_lehninger_hpc3 | 3 | 10 | 15 | 7 | 14 | 22 | 12,724,096,345 |
| uniref50 | hp_pbotc_1st_ed_hpc3 | 3 | 10 | 15 | 7 | 14 | 22 | 12,724,096,345 |
| uniref50 | cys2 | 2 | 12 | 18 | 7 | 12 | 35 | 12,724,096,345 |
| uniref50 | hp_kyte_doolittle2 | 2 | 26 | 33 | 23 | 33 | 35 | 12,724,096,345 |
| uniref50 | hp_lehninger2 | 2 | 29 | 34 | 29 | 34 | 35 | 12,724,096,345 |
| uniref50 | hp_lehninger_c_nonpolar2 | 2 | 29 | 34 | 29 | 34 | 35 | 12,724,096,345 |
| uniref50 | hp_pbotc_1st_ed2 | 2 | 29 | 34 | 28 | 34 | 35 | 12,724,096,345 |
| uniref50 | hp_thomas_dill2 | 2 | 27 | 34 | 25 | 34 | 35 | 12,724,096,345 |
| uniref50 | hp_thomas_dill_no_c2 | 2 | 27 | 33 | 24 | 34 | 35 | 12,724,096,345 |
| uniref90 | protein20 | 20 | 6 | 8 | 6 | 9 | 9 | 46,785,336,514 |
| uniref90 | massspec18 | 18 | 6 | 8 | 6 | 9 | 9 | 46,785,336,514 |
| uniref90 | uniprot18 | 18 | 6 | 8 | 6 | 9 | 9 | 46,785,336,514 |
| uniref90 | hsdm17 | 17 | 6 | 8 | 6 | 9 | 9 | 46,785,336,514 |
| uniref90 | wass14 | 14 | 7 | 9 | 6 | 9 | 10 | 46,785,336,514 |
| uniref90 | mmseqs12 | 12 | 6 | 9 | 6 | 10 | 11 | 46,785,336,514 |
| uniref90 | sdm12 | 12 | 6 | 9 | 6 | 9 | 11 | 46,785,336,514 |
| uniref90 | funcgroups8 | 8 | 8 | 11 | 8 | 11 | 13 | 46,785,336,514 |
| uniref90 | gbmr7 | 7 | 8 | 11 | 8 | 11 | 13 | 46,785,336,514 |
| uniref90 | dayhoff6 | 6 | 8 | 12 | 6 | 12 | 15 | 46,785,336,514 |
| uniref90 | aro_hyd_arg_chg_pol5 | 5 | 9 | 14 | 9 | 14 | 16 | 46,785,336,514 |
| uniref90 | wwmj5 | 5 | 12 | 15 | 11 | 15 | 16 | 46,785,336,514 |
| uniref90 | aro_hyd_chg_pol4 | 4 | 11 | 17 | 10 | 17 | 19 | 46,785,336,514 |
| uniref90 | gbmr4 | 4 | 10 | 15 | 9 | 14 | 19 | 46,785,336,514 |
| uniref90 | polarity4 | 4 | 12 | 16 | 11 | 16 | 19 | 46,785,336,514 |
| uniref90 | hp_lehninger_hpc3 | 3 | 10 | 15 | 7 | 14 | 23 | 46,785,336,514 |
| uniref90 | hp_pbotc_1st_ed_hpc3 | 3 | 10 | 15 | 7 | 14 | 23 | 46,785,336,514 |
| uniref90 | cys2 | 2 | 12 | 18 | 7 | 12 | 37 | 46,785,336,514 |
| uniref90 | hp_kyte_doolittle2 | 2 | 28 | 34 | 25 | 35 | 37 | 46,785,336,514 |
| uniref90 | hp_lehninger2 | 2 | 30 | 36 | 30 | 36 | 37 | 46,785,336,514 |
| uniref90 | hp_lehninger_c_nonpolar2 | 2 | 30 | 35 | 29 | 36 | 37 | 46,785,336,514 |
| uniref90 | hp_pbotc_1st_ed2 | 2 | 30 | 35 | 31 | 36 | 37 | 46,785,336,514 |
| uniref90 | hp_thomas_dill2 | 2 | 29 | 35 | 27 | 36 | 37 | 46,785,336,514 |
| uniref90 | hp_thomas_dill_no_c2 | 2 | 28 | 35 | 27 | 36 | 37 | 46,785,336,514 |
| uniref100 | protein20 | 20 | 6 | 8 | 6 | 9 | 9 | 94,116,933,477 |
| uniref100 | massspec18 | 18 | 6 | 8 | 6 | 9 | 9 | 94,116,933,477 |
| uniref100 | uniprot18 | 18 | 6 | 9 | 6 | 9 | 9 | 94,116,933,477 |
| uniref100 | hsdm17 | 17 | 6 | 8 | 6 | 9 | 10 | 94,116,933,477 |
| uniref100 | wass14 | 14 | 7 | 9 | 6 | 10 | 10 | 94,116,933,477 |
| uniref100 | mmseqs12 | 12 | 6 | 9 | 6 | 10 | 11 | 94,116,933,477 |
| uniref100 | sdm12 | 12 | 6 | 9 | 6 | 10 | 11 | 94,116,933,477 |
| uniref100 | funcgroups8 | 8 | 8 | 11 | 8 | 12 | 13 | 94,116,933,477 |
| uniref100 | gbmr7 | 7 | 8 | 11 | 8 | 11 | 14 | 94,116,933,477 |
| uniref100 | dayhoff6 | 6 | 8 | 12 | 7 | 12 | 15 | 94,116,933,477 |
| uniref100 | aro_hyd_arg_chg_pol5 | 5 | 9 | 14 | 9 | 14 | 17 | 94,116,933,477 |
| uniref100 | wwmj5 | 5 | 12 | 15 | 11 | 16 | 17 | 94,116,933,477 |
| uniref100 | aro_hyd_chg_pol4 | 4 | 11 | 17 | 10 | 17 | 19 | 94,116,933,477 |
| uniref100 | gbmr4 | 4 | 10 | 15 | 9 | 15 | 19 | 94,116,933,477 |
| uniref100 | polarity4 | 4 | 12 | 17 | 12 | 17 | 19 | 94,116,933,477 |
| uniref100 | hp_lehninger_hpc3 | 3 | 10 | 16 | 7 | 14 | 24 | 94,116,933,477 |
| uniref100 | hp_pbotc_1st_ed_hpc3 | 3 | 10 | 15 | 7 | 14 | 24 | 94,116,933,477 |
| uniref100 | cys2 | 2 | 13 | 19 | 7 | 12 | 38 | 94,116,933,477 |
| uniref100 | hp_kyte_doolittle2 | 2 | 28 | 35 | 26 | 36 | 38 | 94,116,933,477 |
| uniref100 | hp_lehninger2 | 2 | 30 | 36 | 31 | 37 | 38 | 94,116,933,477 |
| uniref100 | hp_lehninger_c_nonpolar2 | 2 | 30 | 36 | 30 | 37 | 38 | 94,116,933,477 |
| uniref100 | hp_pbotc_1st_ed2 | 2 | 30 | 36 | 31 | 37 | 38 | 94,116,933,477 |
| uniref100 | hp_thomas_dill2 | 2 | 29 | 35 | 28 | 37 | 38 | 94,116,933,477 |
| uniref100 | hp_thomas_dill_no_c2 | 2 | 29 | 35 | 27 | 37 | 38 | 94,116,933,477 |

## 3. What the table shows, with hp_lehninger2 as the example

- **Human (UniProt UP000005640, 2026_04).** Measured: every possible k-mer appears up to k = 18; at k = 24 fewer than half appear. In the random-letters model: less than one nullpeptide is expected up to k = 19; at k = 24 fewer than half appear.
- **Swiss-Prot (2026_04).** Measured: every possible k-mer appears up to k = 22; at k = 28 fewer than half appear. In the random-letters model: less than one nullpeptide is expected up to k = 22; at k = 29 fewer than half appear.
- **UniRef50 (2026_04).** Measured: every possible k-mer appears up to k = 28; at k = 34 fewer than half appear. In the random-letters model: less than one nullpeptide is expected up to k = 28; at k = 34 fewer than half appear.
- **UniRef90 (2026_04).** Measured: every possible k-mer appears up to k = 29; at k = 36 fewer than half appear. In the random-letters model: less than one nullpeptide is expected up to k = 29; at k = 36 fewer than half appear.
- **UniRef100 (2026_04).** Measured: every possible k-mer appears up to k = 29; at k = 36 fewer than half appear. In the random-letters model: less than one nullpeptide is expected up to k = 30; at k = 37 fewer than half appear.

## 4. Measured minus model occupancy at the measured k_half_occupancy

Negative: fewer k-mers appear than random letters would give at the same number of windows. The difference is taken before rounding, so it can differ by 0.0001 from the difference of the two printed values.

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
| human | aro_hyd_chg_pol4 | 11 | 0.4576 | 0.4668 | -0.0091 |
| human | gbmr4 | 10 | 0.4389 | 0.3604 | +0.0785 |
| human | polarity4 | 11 | 0.4746 | 0.4609 | +0.0138 |
| human | hp_lehninger_hpc3 | 11 | 0.3998 | 0.3245 | +0.0752 |
| human | hp_pbotc_1st_ed_hpc3 | 11 | 0.3882 | 0.3228 | +0.0654 |
| human | cys2 | 12 | 0.4072 | 0.1968 | +0.2105 |
| human | hp_kyte_doolittle2 | 23 | 0.4334 | 0.4422 | -0.0088 |
| human | hp_lehninger2 | 24 | 0.4346 | 0.4802 | -0.0457 |
| human | hp_lehninger_c_nonpolar2 | 24 | 0.4301 | 0.4756 | -0.0455 |
| human | hp_pbotc_1st_ed2 | 24 | 0.4171 | 0.4591 | -0.0421 |
| human | hp_thomas_dill2 | 24 | 0.3430 | 0.3706 | -0.0276 |
| human | hp_thomas_dill_no_c2 | 23 | 0.4732 | 0.4843 | -0.0111 |
| swissprot | protein20 | 7 | 0.0702 | 0.1277 | -0.0576 |
| swissprot | massspec18 | 7 | 0.1114 | 0.1882 | -0.0768 |
| swissprot | uniprot18 | 7 | 0.1218 | 0.2050 | -0.0832 |
| swissprot | hsdm17 | 7 | 0.1178 | 0.1888 | -0.0710 |
| swissprot | wass14 | 7 | 0.3686 | 0.5062 | -0.1376 |
| swissprot | mmseqs12 | 7 | 0.4239 | 0.5351 | -0.1112 |
| swissprot | sdm12 | 7 | 0.3426 | 0.4402 | -0.0976 |
| swissprot | funcgroups8 | 9 | 0.2318 | 0.3184 | -0.0866 |
| swissprot | gbmr7 | 8 | 0.4210 | 0.4351 | -0.0141 |
| swissprot | dayhoff6 | 9 | 0.4977 | 0.5529 | -0.0552 |
| swissprot | aro_hyd_arg_chg_pol5 | 11 | 0.3110 | 0.3940 | -0.0830 |
| swissprot | wwmj5 | 12 | 0.2206 | 0.3393 | -0.1186 |
| swissprot | aro_hyd_chg_pol4 | 13 | 0.3619 | 0.4696 | -0.1078 |
| swissprot | gbmr4 | 11 | 0.4350 | 0.4383 | -0.0033 |
| swissprot | polarity4 | 13 | 0.3315 | 0.4057 | -0.0742 |
| swissprot | hp_lehninger_hpc3 | 12 | 0.4057 | 0.3148 | +0.0909 |
| swissprot | hp_pbotc_1st_ed_hpc3 | 12 | 0.3881 | 0.3148 | +0.0734 |
| swissprot | cys2 | 13 | 0.4091 | 0.1477 | +0.2614 |
| swissprot | hp_kyte_doolittle2 | 27 | 0.3584 | 0.5203 | -0.1619 |
| swissprot | hp_lehninger2 | 28 | 0.3159 | 0.5029 | -0.1870 |
| swissprot | hp_lehninger_c_nonpolar2 | 28 | 0.3103 | 0.4896 | -0.1793 |
| swissprot | hp_pbotc_1st_ed2 | 28 | 0.3051 | 0.5022 | -0.1971 |
| swissprot | hp_thomas_dill2 | 27 | 0.4271 | 0.6384 | -0.2113 |
| swissprot | hp_thomas_dill_no_c2 | 27 | 0.4028 | 0.5990 | -0.1962 |
| uniref50 | protein20 | 8 | 0.2250 | 0.2749 | -0.0499 |
| uniref50 | massspec18 | 8 | 0.3123 | 0.3665 | -0.0542 |
| uniref50 | uniprot18 | 8 | 0.3387 | 0.3903 | -0.0516 |
| uniref50 | hsdm17 | 8 | 0.3126 | 0.3580 | -0.0454 |
| uniref50 | wass14 | 9 | 0.2217 | 0.2600 | -0.0382 |
| uniref50 | mmseqs12 | 9 | 0.3205 | 0.3515 | -0.0309 |
| uniref50 | sdm12 | 9 | 0.2481 | 0.2729 | -0.0248 |
| uniref50 | funcgroups8 | 11 | 0.2584 | 0.2801 | -0.0217 |
| uniref50 | gbmr7 | 10 | 0.4567 | 0.3913 | +0.0655 |
| uniref50 | dayhoff6 | 12 | 0.3242 | 0.3195 | +0.0047 |
| uniref50 | aro_hyd_arg_chg_pol5 | 13 | 0.4704 | 0.4558 | +0.0145 |
| uniref50 | wwmj5 | 14 | 0.4509 | 0.4836 | -0.0327 |
| uniref50 | aro_hyd_chg_pol4 | 16 | 0.3841 | 0.3902 | -0.0061 |
| uniref50 | gbmr4 | 14 | 0.4150 | 0.3186 | +0.0963 |
| uniref50 | polarity4 | 16 | 0.3516 | 0.3338 | +0.0178 |
| uniref50 | hp_lehninger_hpc3 | 15 | 0.4446 | 0.2681 | +0.1766 |
| uniref50 | hp_pbotc_1st_ed_hpc3 | 15 | 0.4330 | 0.2674 | +0.1656 |
| uniref50 | cys2 | 18 | 0.4243 | 0.0601 | +0.3642 |
| uniref50 | hp_kyte_doolittle2 | 33 | 0.4081 | 0.4214 | -0.0134 |
| uniref50 | hp_lehninger2 | 34 | 0.4157 | 0.4807 | -0.0650 |
| uniref50 | hp_lehninger_c_nonpolar2 | 34 | 0.4080 | 0.4700 | -0.0619 |
| uniref50 | hp_pbotc_1st_ed2 | 34 | 0.4018 | 0.4633 | -0.0615 |
| uniref50 | hp_thomas_dill2 | 34 | 0.3339 | 0.3761 | -0.0422 |
| uniref50 | hp_thomas_dill_no_c2 | 33 | 0.4727 | 0.5008 | -0.0281 |
| uniref90 | protein20 | 8 | 0.3687 | 0.5131 | -0.1444 |
| uniref90 | massspec18 | 8 | 0.4564 | 0.5909 | -0.1345 |
| uniref90 | uniprot18 | 8 | 0.4912 | 0.6190 | -0.1278 |
| uniref90 | hsdm17 | 8 | 0.4435 | 0.5590 | -0.1155 |
| uniref90 | wass14 | 9 | 0.3480 | 0.4599 | -0.1119 |
| uniref90 | mmseqs12 | 9 | 0.4266 | 0.5215 | -0.0949 |
| uniref90 | sdm12 | 9 | 0.3432 | 0.4239 | -0.0807 |
| uniref90 | funcgroups8 | 11 | 0.3741 | 0.4451 | -0.0710 |
| uniref90 | gbmr7 | 11 | 0.2662 | 0.2516 | +0.0146 |
| uniref90 | dayhoff6 | 12 | 0.3967 | 0.4269 | -0.0303 |
| uniref90 | aro_hyd_arg_chg_pol5 | 14 | 0.3368 | 0.3860 | -0.0491 |
| uniref90 | wwmj5 | 15 | 0.3248 | 0.4274 | -0.1026 |
| uniref90 | aro_hyd_chg_pol4 | 17 | 0.2905 | 0.3598 | -0.0693 |
| uniref90 | gbmr4 | 15 | 0.3296 | 0.2967 | +0.0329 |
| uniref90 | polarity4 | 16 | 0.4925 | 0.4993 | -0.0068 |
| uniref90 | hp_lehninger_hpc3 | 15 | 0.4982 | 0.3121 | +0.1861 |
| uniref90 | hp_pbotc_1st_ed_hpc3 | 15 | 0.4861 | 0.3126 | +0.1735 |
| uniref90 | cys2 | 18 | 0.4912 | 0.0660 | +0.4251 |
| uniref90 | hp_kyte_doolittle2 | 34 | 0.4935 | 0.5872 | -0.0937 |
| uniref90 | hp_lehninger2 | 36 | 0.3056 | 0.4449 | -0.1393 |
| uniref90 | hp_lehninger_c_nonpolar2 | 35 | 0.4886 | 0.6495 | -0.1609 |
| uniref90 | hp_pbotc_1st_ed2 | 35 | 0.4935 | 0.6898 | -0.1963 |
| uniref90 | hp_thomas_dill2 | 35 | 0.4082 | 0.5610 | -0.1528 |
| uniref90 | hp_thomas_dill_no_c2 | 35 | 0.3845 | 0.5175 | -0.1330 |
| uniref100 | protein20 | 8 | 0.3870 | 0.6504 | -0.2635 |
| uniref100 | massspec18 | 8 | 0.4735 | 0.7058 | -0.2324 |
| uniref100 | uniprot18 | 9 | 0.0947 | 0.2195 | -0.1249 |
| uniref100 | hsdm17 | 8 | 0.4594 | 0.6696 | -0.2101 |
| uniref100 | wass14 | 9 | 0.3640 | 0.5826 | -0.2186 |
| uniref100 | mmseqs12 | 9 | 0.4389 | 0.6125 | -0.1736 |
| uniref100 | sdm12 | 9 | 0.3551 | 0.5101 | -0.1550 |
| uniref100 | funcgroups8 | 11 | 0.3902 | 0.5597 | -0.1695 |
| uniref100 | gbmr7 | 11 | 0.2805 | 0.3147 | -0.0342 |
| uniref100 | dayhoff6 | 12 | 0.4063 | 0.4976 | -0.0913 |
| uniref100 | aro_hyd_arg_chg_pol5 | 14 | 0.3480 | 0.4719 | -0.1238 |
| uniref100 | wwmj5 | 15 | 0.3485 | 0.5691 | -0.2205 |
| uniref100 | aro_hyd_chg_pol4 | 17 | 0.3019 | 0.4552 | -0.1532 |
| uniref100 | gbmr4 | 15 | 0.3453 | 0.3571 | -0.0118 |
| uniref100 | polarity4 | 17 | 0.2752 | 0.3784 | -0.1032 |
| uniref100 | hp_lehninger_hpc3 | 16 | 0.3626 | 0.2549 | +0.1078 |
| uniref100 | hp_pbotc_1st_ed_hpc3 | 15 | 0.4958 | 0.3625 | +0.1333 |
| uniref100 | cys2 | 19 | 0.3635 | 0.0539 | +0.3096 |
| uniref100 | hp_kyte_doolittle2 | 35 | 0.3602 | 0.5879 | -0.2277 |
| uniref100 | hp_lehninger2 | 36 | 0.3388 | 0.6818 | -0.3430 |
| uniref100 | hp_lehninger_c_nonpolar2 | 36 | 0.3309 | 0.6514 | -0.3206 |
| uniref100 | hp_pbotc_1st_ed2 | 36 | 0.3300 | 0.6937 | -0.3636 |
| uniref100 | hp_thomas_dill2 | 35 | 0.4374 | 0.7467 | -0.3093 |
| uniref100 | hp_thomas_dill_no_c2 | 35 | 0.4117 | 0.6938 | -0.2821 |

## 5. UniRef50 against UniRef90 against UniRef100

UniRef50 and UniRef90 are UniRef100 with similar sequences merged at 50% and 90% identity. k is the k_half_occupancy measured in UniRef100. Where that k was not counted in all three levels, the table uses the largest k counted in all three and says so.

| Alphabet | k | Quantity | UniRef50 | UniRef90 | UniRef100 | UniRef50 / UniRef100 |
|---|---|---|---|---|---|---|
| hp_lehninger2 | 35 (largest k counted in all three; k_half_occupancy in UniRef100 is 36) | n_windows | 11,312,219,598 | 42,482,145,299 | 86,347,710,961 | 0.13 |
| hp_lehninger2 | 35 (largest k counted in all three; k_half_occupancy in UniRef100 is 36) | n_observed | 8,261,373,286 | 17,252,804,336 | 18,721,572,297 | 0.44 |
| dayhoff6 | 12 | n_windows | 12,266,046,126 | 45,390,713,121 | 91,599,836,278 | 0.13 |
| dayhoff6 | 12 | n_observed | 705,659,083 | 863,458,735 | 884,422,989 | 0.80 |
| protein20 | 8 | n_windows | 12,432,460,423 | 45,897,517,913 | 92,514,637,475 | 0.13 |
| protein20 | 8 | n_observed | 5,759,763,651 | 9,438,613,273 | 9,906,385,494 | 0.58 |

From UniRef100 to UniRef50: hp_lehninger2 (k = 35): windows fall by 87%, observed k-mers by 56%; dayhoff6 (k = 12): windows fall by 87%, observed k-mers by 20%; protein20 (k = 8): windows fall by 87%, observed k-mers by 42%.

n_observed(UniRef50) <= n_observed(UniRef90) <= n_observed(UniRef100) at every k counted in all three: holds for all 24 alphabets.

## 6. Checks

| Check | What | Status | Detail |
|---|---|---|---|
| C1 | Hand example MKVLA + MKVXLA, hp_lehninger2, k = 2: 7 windows, 3 observed, 1 nullpeptide | pass when run by hand | cargo test `c1_hand_example` |
| C2 | First 2,000 records of Swiss-Prot 2026_04: Python set count equals Rust count (protein20 k 1-3, hp_lehninger2 k 5, 10, 15, dayhoff6 k 3, 5, 7) | pass when run by hand | pytest `test_c2_first_2000_swissprot_records` |
| C3 | n_observed is at most the number of possible k-mers and at most n_windows, in every row (all databases) | pass | 0 of 2235 rows break it |
| C4 | As k grows, occupancy never rises, and n_observed never grows by more than a factor of the number of letters (all databases) | pass | 0 rises: [] |
| C5 | Each count run found the same n_windows as `windows.tsv`, at every k (all databases) | pass | 0 of 2235 rows differ from windows.tsv |
| C6 | protein20 at k = 1 observes all 20 amino acids (Swiss-Prot (2026_04)) | pass | n_observed = 20 |
| C7 | The 20 residue counts equal a table made separately with seqkit (Swiss-Prot (2026_04)) | pass | 20 counts vs results/kmer_occupancy/reference/swissprot_2026_04_residue_counts.csv; differences: none |
| C8 | Every merged database has a finished count, with its log, for every alphabet (all databases) | pass | 120 of 120 counts found |
| C9 | Every count was made with the residue groups used here, under the counter's present counting rules (all databases) | pass | 0 differ |
| C10 | All merged databases have the same release label, as typed in when they were counted (all databases) | pass | 2026_04 |
| M1-M5 | Random-letters model tests in cargo; also a Python sum over every one of the a^k k-mers matches | pass when run by hand | cargo tests `m1`-`m4_m5`; pytest `test_expected_matches_sum_over_every_kmer` |

Also tested: random proteins with lower case and non-standard residues, 2- and 20-letter alphabets, every counted k, against a plain set count (cargo and pytest); an X-rich protein where n_observed must stay at or below 2^k; a mutated counter (no reset at a non-standard residue) fails the tests.

C3 to C10 are read from `checks.tsv`, which the merge script writes. C1, C2, M1-M5 and the tests in the paragraph above were run by hand; this report does not re-run them or read their result from a file. C2 needs the Swiss-Prot file (`~/data/uniprot/2026_04/uniprot_sprot.fasta.gz`) and is skipped on a machine without it, which includes GitHub's.

A second count, made with numpy from the same FASTA files, covers human (24 of 24 alphabets) and swissprot (24 of 24 alphabets), at each alphabet's first k with a nullpeptide. The number of windows and the number of nullpeptides equal the tables in 48 of 48 cases. `nullpeptides_numpy_check.tsv`, from `scripts/kmer_occupancy_check_nullpeptides.py`, has the counts and the first 20 nullpeptides. In those, each letter is the first amino acid of its group and stands for the whole group.

Change in human from release 2026_03 to 2026_04: no alphabet changed in any of the k values of section 2. The number of nullpeptides at the first k with one changed in funcgroups8 (7,124 to 7,125); wwmj5 (4,464 to 4,461). Every alphabet is in `change_from_last_release.tsv`.

Change in swissprot from release 2026_03 to 2026_04: no alphabet changed in any of the k values of section 2. The number of nullpeptides at the first k with one changed in wass14 (572 to 570); mmseqs12 (2,465 to 2,460); sdm12 (4,110 to 4,103); gbmr7 (508 to 503); wwmj5 (11,337 to 11,291); hp_lehninger2 (981 to 970); hp_thomas_dill_no_c2 (60 to 59); massspec18 (45,801 to 45,685). Every alphabet is in `change_from_last_release.tsv`.

## 7. The old "negative space" figure

The figure "How much of HP space is negative space? (hp alphabet, Swiss-Prot)" is made in `notebooks/24-kmer-frequency-spectra-across-alphabets-ksizes.ipynb` (on main). Its `unique_kmers` is read from the header of the `kmerseek index --kmer-stats-out` histogram files, which use sourmash's `hp` encoding. That encoding turns any residue outside its table into the letter X (`aa_to_hp` returns `b'X'` for an unknown residue, sourmash 0.20.0 `src/encodings.rs`). So the count is over three symbols, h, p and X, and can pass 2^k; at k = 15 the notebook prints 72,543 against 32,768, which is 39,775 too many. A count made on 2026-12-19 while planning this work found 42,491 distinct k = 15 k-mers holding X in the notebook's Swiss-Prot copy. That is enough to account for the excess, but the numbers do not match exactly: 32,768 + 42,491 = 75,259, which is 2,716 more than the notebook's 72,543. The difference was not traced, and the count was not re-run here. The notebook was not edited. The counter here skips every window with a non-standard residue, and a test (`test_x_rich_protein_never_exceeds_a_to_k`) checks n_observed stays at or below 2^k.

## 8. Caveats

- Related and duplicated proteins lower n_observed below what the same number of unrelated windows would give. This pushes the measured line below the model's.
- Overlapping windows are not independent, and letters in proteins are not drawn independently. The model treats both as independent. How much of the gap between measured and model comes from this was not measured.
- The measured line is not always below the model. Alphabets where measured occupancy exceeds the model by more than 0.05 at some k (largest gap in brackets): human: cys2 (+0.36), gbmr4 (+0.14), hp_lehninger_hpc3 (+0.12), hp_pbotc_1st_ed_hpc3 (+0.12); swissprot: cys2 (+0.44), gbmr4 (+0.07), hp_lehninger_hpc3 (+0.17), hp_pbotc_1st_ed_hpc3 (+0.16); uniref50: cys2 (+0.73), dayhoff6 (+0.07), gbmr4 (+0.19), gbmr7 (+0.08), hp_kyte_doolittle2 (+0.06), hp_lehninger_hpc3 (+0.27), hp_pbotc_1st_ed_hpc3 (+0.27), polarity4 (+0.08); uniref90: cys2 (+0.74), gbmr4 (+0.14), hp_lehninger_hpc3 (+0.28), hp_pbotc_1st_ed_hpc3 (+0.28); uniref100: cys2 (+0.71), gbmr4 (+0.10), hp_lehninger_hpc3 (+0.26), hp_pbotc_1st_ed_hpc3 (+0.26). C is a letter on its own in 11 of the 24 alphabets. 3 of them pass 0.05 in every database (cys2, hp_lehninger_hpc3, hp_pbotc_1st_ed_hpc3; 2 or 3 letters each), 1 in some databases only (dayhoff6), and 7 in none. If C clusters inside proteins, k-mers with several copies of it are seen more often than independent letters would allow. That was not tested here, and it cannot explain every alphabet listed: gbmr4 has no letter that is C alone and passes 0.05 in every database (largest gap +0.19, in uniref50); gbmr7, hp_kyte_doolittle2, polarity4 also have no letter that is C alone.
- A nullpeptide is not shown to be forbidden by biology. A k-mer can be absent because the database is too small; section 4 shows how far each alphabet is from the model.
- The k values belong to an (alphabet, database) pair, not to the alphabet alone: a larger database fills more of the space.
- The model is a reference line, not a test of protein function.

## 9. Not computed, and why

- NA values in the summary for the databases counted: 0.
- Rows where the model was not computed: 0. The model adds up one term for each way k residues can be shared out among the letters, and is skipped above 1e9 terms (marked `too_many_count_vectors` in the table).

## Run details

- Cargo.lock is committed in `tools/kmer_occupancy/`. The bitmaps below are the counter's memory: one bit per possible k-mer, saying whether it was seen.
- The counts of uniref50, uniref90 and uniref100 were made on Sherlock, Stanford's computing cluster, by the program from the build job, which loads `rust/1.90.0`.
- The counts of human and swissprot were made in job 56836062 on Sherlock on 2026-12-23, by the program built in that job from commit b3e744fa with `rust/1.90.0`.
- human: 24 count runs, 14 s in total on 16 threads; median 1.39e+06 residues per second per thread (reading the FASTA on one thread is included); largest bitmaps 0.02 GiB.
- swissprot: 24 count runs, 162 s in total on 16 threads; median 2.19e+06 residues per second per thread (reading the FASTA on one thread is included); largest bitmaps 0.86 GiB.
- uniref50: 24 count runs, 8361 s in total on 16 threads; median 2.45e+06 residues per second per thread (reading the FASTA on one thread is included); largest bitmaps 36.26 GiB.
- uniref90: 24 count runs, 38227 s in total on 16 threads; median 2.1e+06 residues per second per thread (reading the FASTA on one thread is included); largest bitmaps 94.36 GiB.
- uniref100: 24 count runs, 85958 s in total on 16 threads; median 1.83e+06 residues per second per thread (reading the FASTA on one thread is included); largest bitmaps 249.36 GiB.
- Inputs: `input.tsv` in each database's raw folder has the release, path and size, and the sha256 for human and swissprot. No sha256 was computed for uniref50, uniref90 and uniref100.
- Compared by hand on 2026-12-23 with the files of PR 286 (commit 46d9287d), which were counted with seqkit: the 20 residue counts of human, swissprot, uniref50, uniref90 and uniref100 are the same. Both PRs read the same downloaded files of human and swissprot, so this checks the counting, not the download. The md5 (a checksum) of the Swiss-Prot file is the one in UniProt's `RELEASE.metalink`; for the human file no published md5 was compared.
- UniRef: the download job stops unless the md5 of the .gz is the one PR 257 recorded. The record of that was not copied here for uniref50, uniref90 and uniref100.
- The groups of the 24 alphabets are in `tools/kmer_occupancy/alphabets_24.tsv`, copied from PR 248's `tables/suppfig1_24_values.csv`.
