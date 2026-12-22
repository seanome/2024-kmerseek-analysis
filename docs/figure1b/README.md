# Figure 1b: bits per letter of four kmerseek alphabets in five protein databases

![Figure 1b](Figure1b_bits_per_letter_uniref_swissprot_human.png)

Each dot is the information one letter carries when a protein is written in that
alphabet: H = -sum of p log2 p over the alphabet's letters, where p is the share of all
standard residues in the database that fall in that letter. Swiss-Prot is the filled
dot, the other four databases open grey circles, and the value to three decimals is
printed at the right of each row. This is the entropy of one letter. It is not a search
score and not the chance that two letters match.

Each panel has its own x scale, zoomed to its five values, and under each panel is the
spread: (highest - lowest) / the Swiss-Prot value (Protein20 0.4%, Dayhoff6 1.8%, H/P
0.3%, Cys2 50%). This design is Olga's, from her review of PR 257 on 2026-12-19. It
replaces the first version and the v7 spec's shared 0 to 4.322 bit axis with bars from
zero, on which the differences between databases could not be seen. Because the scales
differ, compare dots within a panel, not across panels.

Colour: vermillion means only "Swiss-Prot". Gold and blue mean hydrophobic and polar in
the class key. The alphabet colour swatches of the bar version were removed, because
colour no longer marks the alphabet.

The residue classes come from kmerseek v0.6.0's own source (commit `defb2b0`); the four
shown are Protein20, Dayhoff6, H/P (`hp_lehninger2`) and Cys2. The other 20 v0.6.0
alphabets are in `bits_per_letter_all_alphabets.tsv`.

## Databases

| Row | File | UniProt release | What is counted |
|---|---|---|---|
| UniRef100 | `uniref100.fasta.gz` | 2026_04 | one representative per cluster, all clusters |
| UniRef90 | `uniref90.fasta.gz` | 2026_04 | same |
| UniRef50 | `uniref50.fasta.gz` | 2026_04 | same |
| Swiss-Prot | `uniprot_sprot.fasta.gz` | 2026_03 (same file as panel c) | every reviewed canonical entry |
| Human | `UP000005640_9606.fasta.gz` | 2026_03 | the reference proteome, one canonical sequence per gene; isoforms not included |

Why these releases and why no published frequencies were used: `decision_log.md`.
Checksums, record counts and residue totals: `database_manifest.tsv`.

## Results

Bits per letter, full precision (`bits_per_letter_wide.tsv`):

| Alphabet | UniRef100 (2026_04) | UniRef90 (2026_04) | UniRef50 (2026_04) | Swiss-Prot (2026_03) | Human (2026_03) |
|---|---|---|---|---|---|
| Protein20 | 4.159201083627128 | 4.159401283307076 | 4.1742772122147755 | 4.168080164895756 | 4.177094504511741 |
| Dayhoff6 | 2.24045184820121 | 2.239987001747309 | 2.2562549428662813 | 2.25767185567928 | 2.2807196486229193 |
| H/P | 0.9969303283143189 | 0.9970178155321507 | 0.9994570432251578 | 0.9977397704777038 | 0.9999876160929193 |
| Cys2 | 0.10541027456226754 | 0.10620565634677881 | 0.11965081438853525 | 0.10563561944486086 | 0.1579287614129563 |

Spread over the five databases (`alphabet_ranges.tsv`):

| Alphabet | Lowest | Highest | Range (bits) | Spread (range / Swiss-Prot) |
|---|---|---|---|---|
| Protein20 | 4.159 UniRef100 | 4.177 Human | 0.018 | 0.43% |
| Dayhoff6 | 2.240 UniRef90 | 2.281 Human | 0.041 | 1.80% |
| H/P | 0.997 UniRef100 | 1.000 Human | 0.003 | 0.31% |
| Cys2 | 0.105 UniRef100 | 0.158 Human | 0.053 | 49.7% |

- The choice of database changes Protein20, Dayhoff6 and H/P by at most 0.041 bits per
  letter (Dayhoff6's range). Over a 7-mer that is under 0.3 bits. At each alphabet's
  matched k below it is 0.13 bits for a Protein20 7-mer, 0.53 bits for a Dayhoff6 13-mer
  and 0.089 bits for an H/P 29-mer (range x k).
- Cys2 is the one alphabet where the database matters. Cysteine is 2.30% of human
  residues and 1.39% of Swiss-Prot residues, so a human Cys2 letter carries 0.158 bits
  against 0.106 (49.5% more). The difference seen in the v5 figure (0.155, from Košmrlj et
  al. 2008) survives the new count and is slightly larger. UniRef50 sits between them
  (1.62% cysteine, 0.120 bits); UniRef100 and UniRef90 sit with Swiss-Prot.
- H/P is close to 1 bit everywhere because the hydrophobic and polar classes are close
  to half each (hydrophobic: 52.8% of Swiss-Prot residues, 49.8% of human). Human H/P is 0.99999 bits, which
  prints as 1.000; the dot is drawn at its true position.
- The k whose k-mer carries closest to 7 x H(Protein20, Swiss-Prot) = 29.18 bits is the
  same in all five databases for Protein20 (7), Dayhoff6 (13) and H/P (29). For Cys2 it
  is 277, 275, 244, 276 and 185 (UniRef100, UniRef90, UniRef50, Swiss-Prot, human).
  All 24 alphabets: `bits_per_letter_all_alphabets.tsv`.
- These are nearest k, which can fall short of the target: an H/P 29-mer carries 28.93
  bits in Swiss-Prot. They are not the k of Supplementary Fig. S1h or SF3b. Both of
  those mark the first whole k that reaches the target. S1h uses the same 29.18 bits
  (Swiss-Prot) and gives 30 for H/P and 277 for Cys2
  (`tables/suppfig1_ghi_values.csv`). SF3b uses 29.220 bits (UniRef50) and gives 30
  and 245 (`tables/sf3b_kmer_length.tsv`).

## Files

| File | What it holds |
|---|---|
| `database_manifest.tsv` | per database: release, URL, bytes, md5, sha256, records (and UniProt's official count), residue totals, every check |
| `residue_counts.tsv` | count and frequency of each standard residue |
| `excluded_symbols.tsv` | X, B, Z, J, U, O, stops, gaps: counted, left out of frequencies |
| `class_frequencies.tsv` | every class of every v0.6.0 alphabet: residues, count, probability |
| `bits_per_letter.tsv` | long format, full precision, 24 alphabets x 5 databases |
| `bits_per_letter_wide.tsv` | the four figure alphabets x five databases |
| `bits_per_letter_all_alphabets.tsv` | supplementary: all 24 alphabets, with the k whose k-mer is nearest to 7 x H(Protein20, Swiss-Prot) bits |
| `alphabet_ranges.tsv` | min, max and range over the five databases, per alphabet, and the spread (range / Swiss-Prot value) |
| `Figure1b_labels.tsv` | the 20 printed labels, each next to its full-precision value |
| `alphabets_v060.tsv` | the 24 alphabets' classes, parsed from kmerseek v0.6.0 by `extract_alphabets.py` |
| `sources.tsv` | hand-entered source facts per database (URL, release, download record) |
| `counts/<database>/` | what each Sherlock counting job wrote (see below) |
| `render/<database>.tsv` | amino_acid, count: the input format of the v5 `figure.py` panel b |
| `provenance.md` | jobs, versions, hashes, reused vs downloaded |

## Rebuild

From the repo root, on the laptop (seconds):

    make figure1b

This runs `entropy.py` (tables, with every check), `panel_b.py` (SVG, PDF, 600 dpi PNG)
and `tests/test_figure1b_entropy.py`.

Counting from scratch, on Sherlock (`docs/figure1b/sherlock/`):

    sbatch setup_env.sbatch                       # seqkit, pigz, datamash in $GROUP_HOME
    sbatch download_uniref.sbatch uniref50        # and uniref90, uniref100
    sbatch count_residues.sbatch UniRef50 $SCRATCH/uniprot/2026_04/uniref/uniref50/uniref50.fasta.gz '^UniRef50_' $SCRATCH/uniprot/fig1b-counts
    sbatch run_count_tests.sbatch <repo copy>     # the seqkit tests

then copy `$SCRATCH/uniprot/fig1b-counts/<database>/` into `counts/`.

The 2026-12-19 downloads and counts were written to `$GROUP_SCRATCH/uniprot/` (see
`provenance.md`); the scripts now write to your own `$SCRATCH`, so the group's space is not used.

## Putting panel b into Figure 1

The standalone panel is 183 mm wide and 72 mm tall, with editable text in the SVG.
Figure 1 keeps its width: place panel b under panel a and move panels c and d down
together by the panel's height; do not shrink the text to fit. If the v5 `figure.py` is
used instead, copy `render/*.tsv` (UniRef100.tsv, UniRef90.tsv, UniRef50.tsv,
Swiss-Prot.tsv, Human.tsv) into its render folder and run its `panel_b.py` without
`--preview`; then check that no "pending" row and no Košmrlj et al. human frequencies
remain, and add the releases to the row labels. Panel d is a separate PR.
