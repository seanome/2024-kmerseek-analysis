# SF1 facts for the caption

Facts only, not a caption. Figure: `figures/sf1_alphabets.{pdf,svg,png}`. Values drawn:
`tables/sf1_alphabets.tsv`. Script: `scripts/plot_sf1.py`.

## Box widths in panel a

- Database: UniRef50, release 2026_04 (release note dated 04-Nov-2026).
- Width of a box = the class's share of the 20 standard amino acids in UniRef50. X, B, Z,
  U and O are not counted.
- Source file: `docs/figure1b/class_frequencies.tsv` at commit 7056544 (PR 257). It is
  copied unchanged to `tables/figure1b_class_frequencies_7056544.tsv`, and only its
  `dataset = UniRef50` rows are used.

## Alphabet definitions

- Classes come from `tables/suppfig1_24_values.csv` at commit 3f400df (PR 248).
- That csv takes its classes from kmerseek `src/rust/alphabets.rs` at commit
  22fc998a8d00e24faf9db6e4a6e25c8f95a727c3. A snapshot of that file is in
  `tables/suppfig1_alphabets_source.rs`.
- At 3f400df, the classes of `hp_pbotc_1st_ed_hpc3` and `cys2` were typed into
  `plot_suppfig1_24.py` by hand. They match that snapshot.
- In each HP alphabet, the hydrophobic class is the class containing AFILMV. The script
  checks this against the first argument of `build_hp` / `build_hpc` in the snapshot.

## The three residue groups in panel b (eight HP alphabets)

- Hydrophobic in all eight: A F I L M V.
- Polar in all eight: D E H K N Q R S T.
- Differ between the eight: C G P W Y.

How many of the eight put each differing residue in the hydrophobic class:

| Residue | Hydrophobic | Other classes |
|---|---|---|
| C | 4 | 2 polar, 2 in a class of its own (`hp_lehninger_hpc3`, `hp_pbotc_1st_ed_hpc3`) |
| G | 3 | 5 polar |
| P | 5 | 3 polar |
| W | 7 | 1 polar (`hp_kyte_doolittle2`) |
| Y | 7 | 1 polar (`hp_kyte_doolittle2`) |

Residues in the hydrophobic class, out of 20:

| Alphabet | Residues in h |
|---|---|
| `hp_lehninger_hpc3` | 10 |
| `hp_pbotc_1st_ed_hpc3` | 9 |
| `hp_kyte_doolittle2` | 7 |
| `hp_lehninger2` | 10 |
| `hp_lehninger_c_nonpolar2` | 11 |
| `hp_pbotc_1st_ed2` | 10 |
| `hp_thomas_dill2` | 9 |
| `hp_thomas_dill_no_c2` | 8 |
