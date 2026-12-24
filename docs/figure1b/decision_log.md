# Figure 1b decision log: where each database's amino acid counts come from

Written 2026-12-19 by Claude Code at Olga's request.

## 1. Published amino acid frequencies: looked for first, none used

The spec asks for a published 20-number vector for each database, so the large FASTA
files would not need counting. Two leads were checked. Neither gives a vector we can use.

| Source | What it has | Why it is not used |
|---|---|---|
| Elnaggar et al., ProtTrans, IEEE TPAMI 2022, https://doi.org/10.1109/TPAMI.2021.3095381, supplementary figure "dataset comparison", panel d (numbered Fig. 9 or Fig. 10 depending on the version; arXiv 2007.06225) | A plot of the frequency of each amino acid in UniRef50, UniRef100 and BFD | Only a plot: no table of numbers was found in the paper, the arXiv or bioRxiv supplement, or the model cards. Reading values off a plot cannot give three decimals of entropy. The UniRef releases are from 2018 to 2020 (UniRef100 had 216 million sequences then, 227 million now). B, O, U and Z were turned into X before training. The third series is BFD, not UniRef90. |
| Capone et al., BMC Bioinformatics 2010, 11:383, https://doi.org/10.1186/1471-2105-11-383 | Counts of overlapping five-residue peptides in UniRef100 | These are counts of pentamers, not single residues, and they cannot be turned into residue totals. Sequences with ambiguous letters and repeated sequences were removed first. UniRef90 and UniRef50 results are "not shown". The release is from 2010. |

UniProt's release notes give the number of clusters in each UniRef level but not their
amino acid composition. UniProt's Swiss-Prot statistics page
(https://web.expasy.org/docs/relnotes/relstat.html) gives composition to two decimals as a
percentage, which is too coarse for the three-decimal labels, and we already have exact
Swiss-Prot counts.

Decision: count every database from its FASTA file.

## 2. Releases: the current one for UniRef, 2026_03 for Swiss-Prot and human

Olga's choice (2026-12-19):

- **UniRef100, UniRef90, UniRef50: release 2026_04** (04-Nov-2026), the current release.
  The files are the official `uniref<NN>.fasta.gz`, one representative sequence per
  cluster. Each was checked against the byte count and md5 in that release's
  `RELEASE.metalink`. The cluster counts in the release notes (227,086,028; 125,724,408;
  41,243,524) are checked against the number of records counted.
- **Swiss-Prot: release 2026_03**, the file notebook 300 downloaded, whose counts are identical to those panel c and notebook 363 use, so panel b
  and panel c share their Swiss-Prot numbers. The count must reproduce 575,748 records,
  209,008,777 standard residues and the four entropies of notebook 363 before anything is
  plotted; it does, exactly.
- **Human: `UP000005640_9606.fasta.gz`, release 2026_03.** This is the copy notebook 300
  downloaded on 2026-10-21 (Last-Modified 15-Sep-2026, while 2026_03 was current), sha256
  checked against notebook 300's `db_manifest.tsv`. It holds one canonical sequence per
  gene (the isoforms are in a separate file, not used). UniProt does not keep old
  reference proteome files outside a 2026_03 archive of the whole knowledgebase, so this
  copy is the only 2026_03 human file we have. The 2026_04 README lists 20,652 human
  canonical proteins, the same number as this 2026_03 file.

The figure labels every row with its release, so the mix (2026_04 for UniRef, 2026_03 for
Swiss-Prot and human) is visible. Notebook 300 also holds a UniRef90 file from 2026_03;
it is not used, because Olga asked for the current UniRef release.

### Changed on 2026-12-23: Swiss-Prot and human are 2026_04 too

Olga asked for the two to be recounted once the k-mer counts of Supplementary Fig. 1d were on
2026_04 (PR 284). All five databases are now release 2026_04; the choices above are how it was
before. No value moves by more than 0.0001 bits per letter, and no matched k changes. The
reference that the Swiss-Prot count must reproduce is now a second count of the same file by
the Rust counter in `tools/kmer_occupancy` (576,073 records, 209,193,658 standard residues).

## 3. Counting tool

Olga's choice: an established counter, not our own code. seqkit 2.14.0 (bioconda)
`fx2tab -n -l -C <letter>` prints each record's length and its count of each letter (case
ignored); awk adds the columns. One finding from testing: `seqkit fx2tab -C '*'` and
`-C '-'` do not count those symbols (on 20,000 Swiss-Prot records they returned
6,570,086 and 6,998,130 where the file has none). Those two were dropped from `-C`;
anything that is not one of the 26 letters falls into "other" (total length minus the
26), and a second pass, `seqkit seq -s | tr -d 'A-Za-z' | fold -w1 | sort | uniq -c`,
lists what "other" is made of. A different route, `seqkit seq -s | fold -w1 | sort |
uniq -c`, recounts the first 20,000 records of every file; it must agree letter by letter.

## 4. What is counted

All records of each file, every residue as written (no masking of low-complexity
sequence, no per-protein averaging, no weighting by cluster size). Frequencies use the 20
standard residues only. X, B, Z, J, U, O, stops and gaps are counted and reported in
`excluded_symbols.tsv` but left out of the frequencies.
