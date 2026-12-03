# kmerseek benchmarks: Methods headers and key sentences

Written 2026-12-03. One entry per benchmark tried so far. Each has the header it would take
in the Methods, one key sentence saying what it tested, the data and tools, and where it
stands. Numbers come from the pull requests and notebooks named in each entry and from
`data/paper_map.json`; none was re-computed for this file.

![What each benchmark tests](../figures/benchmark_tests_all.png)

**Figure.** What each benchmark tests, seven drawings shown together. Each is also saved on
its own as `figures/benchmark_tests_<name>.svg` and `.png`, to become panel a of that
benchmark's figure. A protein is a line and a domain or motif is a box. Blue is a label
known in the database, orange is what the search matched and placed, green is the true
label, which the search never sees. The organism drawings are simple shapes made in the
script, not published silhouettes. Drawn by `scripts/make_benchmark_test_drawings.py`.

Two terms used below. Fmax is the best F1 score (the balance of precision and recall) over
all score cut-offs; higher is better. A setting is one alphabet with one k-mer length, for
example dayhoff6 at k = 9.

## Summary

| Header | What it tested | Stands at |
|---|---|---|
| 1. Placing Pfam domains across species | Does a match put a domain on the right residues? | Run on the August build; 0.5.0 not run |
| 2. Recall by domain length | Is kmerseek better on short domains? | Done |
| 3. Domains only kmerseek places | Does kmerseek place any domain the aligners miss? | Done, negative |
| 4. Shuffled queries | How many calls does a query with no relatives get? | Done |
| 5. Combining settings | Do several settings together beat the best one? | Draft |
| 6. Short linear motifs (ELM) | Does it work on labels of 3 to 10 residues? | Done, negative |
| 7. Disordered regions (DisProt) | Does it work where there is no fixed structure? | Run stopped part-way |
| 8. Globins, lysozymes and cystatins | Does it reach very distant relatives in well-known families? | Done |
| 9. SCOPe40 | Do proteins of the same family or fold rank first? | Done for k from k_min up; shorter k unfinished |
| 10. Proteins other tools find nothing for | Does kmerseek find anything where phmmer, jackhmmer and MMseqs2 do not? | Done, negative |
| 11. Domains Pfam added later | Would a 2020 search have placed a domain described by 2026? | Pilot only |
| 12. Pfam pairs, other tools | How well do the other tools separate same-family pairs? | Other tools only |
| 13. Speed and memory | How long and how much memory against Swiss-Prot? | Done |
| 14. Why a two-letter alphabet could work | Do related proteins keep their hydrophobic/polar pattern? | Done |

## 1. Placing Pfam domains across species

**Key sentence.** We asked whether a kmerseek match between a human protein and a protein of
another species puts a Pfam domain on the right residues of the human protein.

- Queries so far: 998 human proteins (chromosome 6, plus partners of the MHC on other
  chromosomes). This was a test set, to check the pipeline and learn how long things take.
  The run for the paper is every human protein against the same nine species.
- Targets: nine Quest for Orthologs proteomes: mouse, chicken, zebrafish, *Ciona*, fly,
  worm, yeast, *Arabidopsis*, *E. coli*.
- Each Pfam domain on a matched target protein is copied to the matched residues of the
  query. A copied domain is right when it and the true human domain overlap by half or more
  of their combined length.
- Compared with MMseqs2, phmmer, jackhmmer, HHblits, Foldseek, Reseek and ProstT5.
- Result so far (kmerseek build of 2026-08-24): Fmax 0.02 to 0.06 for kmerseek, best 0.063
  (dayhoff6, k = 9). MMseqs2 scores 0.31 under the first placement rule and 0.50 under the
  corrected one (PR 218).
- Open: kmerseek 0.5.0 has never been run (PR 226). Rescoring the other tools with
  the corrected rule stopped part-way on 2026-11-10 (426 score files written).
- Pipeline: `nextflow-runs/qfo-pfam-region-benchmark`.

## 2. Recall by domain length

**Key sentence.** We asked whether kmerseek places short domains better than long ones, since
a single shared k-mer covers a larger share of a short domain.

- Same queries and targets as section 1. Notebook 227, PR 37.
- Result: the best setting places 0.365 of domains under 50 residues and 0.060 of domains of
  200 residues or more. phmmer and Foldseek improve with length.

## 3. Domains only kmerseek places

**Key sentence.** We asked whether kmerseek places any Pfam domain that every alignment tool
misses.

- Held-out half of 21,915 rows, one row per human Pfam domain and species. PR 86.
- Result: no held-out domain is placed only by kmerseek. In 183 cases kmerseek's boundaries
  are closer to the true domain than the aligners'.

## 4. Shuffled queries

**Key sentence.** We asked how many domain calls a query gets when it has the composition of
a real protein but no relatives.

- Each of the 998 queries shuffled once, keeping its pairs of neighbouring residues, and
  searched against zebrafish. Notebook 263, PR 103.
- Result: 335 calls at E < 10 for shuffled queries against 891 for real ones (38%). At
  E < 1, 22 against 673 (3%).

## 5. Combining settings

**Key sentence.** We asked whether calls from several settings together beat the single best
setting.

- Three ways to combine: keep calls all settings agree on, take the best of n, or vote.
  Compared with the single best setting, phmmer and a Kyte-Doolittle hydrophobicity scan.
- Notebooks 261 to 264, PRs 98, 102, 103, 104. Draft, no headline number yet.

## 6. Short linear motifs (ELM)

**Key sentence.** We asked whether kmerseek can move a motif of 3 to 10 residues from one
species' protein to its relative in another, where alignment tools have little to hold on to.

- ELM motif instances in eight species. Notebooks 250 and 253; PRs 51, 58, 69, 71, 72.
- Result: kmerseek places no motif that all the other tools miss.

## 7. Disordered regions (DisProt)

**Key sentence.** We asked whether kmerseek can move a function label onto a disordered
region, which has no fixed structure for a structure-based tool to match.

- DisProt regions and their function labels. Notebook 251; PRs 53, 115.
- Stands at: the full run stopped at 716 of 1,353 tasks and the answer tables were never
  built, so there is no number.
- Pipeline: `nextflow-runs/disprot-benchmark`.

## 8. Globins, lysozymes and cystatins

**Key sentence.** We asked whether kmerseek carries a label between very distant members of
three families whose relationships are known from structure.

- Notebook 252, PR 55. Pipeline: `nextflow-runs/deep-twilight-controls`.
- No headline number recorded in `data/paper_map.json`.

## 9. SCOPe40

**Key sentence.** We asked whether, for a domain of known structure, kmerseek ranks domains
of the same family, superfamily or fold above the first domain of a different fold.

- Every SCOPe40 domain searched against all the others, the test used for MMseqs2 and
  Foldseek. The score is the share of true pairs found before the first false one, averaged
  over queries (AUC; higher is better).
- kmerseek 0.4: 229 settings, six search options each. Notebook 277, PR 107.
- Result: best family AUC 0.295 (mmseqs12, k = 6), against 0.403 for MMseqs2 and 0.817 for
  Foldseek. The best two-letter hydrophobic/polar setting reaches 0.115.
- Open: the run with k below each alphabet's shortest planned k stood at 1,473 of 1,520
  searches on 2026-10-13 and was not finished.
- Pipelines: `nextflow-runs/scope40-benchmark-aws`, `scope40-hitlists`,
  `scope40-lowcomplexity-null`.

## 10. Proteins other tools find nothing for

**Key sentence.** We asked whether kmerseek finds a database match for proteins that phmmer,
jackhmmer and MMseqs2 all leave without one once the query's close relatives are removed.

- Each species' whole proteome is searched against Swiss-Prot with the query's own taxonomic
  class taken out (human against Swiss-Prot without mammals). A protein with no hit from the
  three tools is called dark.
- Dark share: 1.6% (chicken) to 45% (worm, *Botryllus*).
- Result: over 230 settings, kmerseek found one known Pfam domain on a dark protein. Of 733
  best hits that could be judged, 726 were wrong. The dark proteins it does reach are rich
  in low-complexity sequence.
- Notebook 279; PRs 30, 47, 57, 120.
- Planned, not run (Olga, 2026-12-03): taking out the whole class leaves no close relative
  at all, which is a very hard test. Repeat it five times, taking out the query's species,
  then its genus, family, order and class, and report how the matches fall off from one
  level to the next.
- Proteins in Swiss-Prot at each level (laptop copy of the flat file dated 2025-07-03,
  572,970 entries; `data/swissprot_clade_counts/human_mouse_clade_counts.json`):

  | Level | Mouse | Proteins | Human | Proteins |
  |---|---|---|---|---|
  | species | *Mus musculus* | 17,228 | *Homo sapiens* | 20,417 |
  | genus | *Mus* | 17,273 | *Homo* | 20,418 |
  | family | Muridae | 25,631 | Hominidae | 23,975 |
  | order | Rodentia | 27,199 | Primates | 27,189 |
  | class | Mammalia | 67,893 | Mammalia | 67,893 |

  The genus level adds almost nothing: 45 proteins for mouse (7 of them from *Mus musculus*
  subspecies, 38 from ten other *Mus* species) and 1 for human (a Neanderthal entry). So
  removing the genus is nearly the same search as removing the species.

## 11. Domains Pfam added later

**Key sentence.** We asked whether a kmerseek search of Pfam 33.1 (2020) would have placed
domains that Pfam first described by release 38.2 (2026).

- Only the 2020 release is searched; the 2026 release is the answer.
- Notebook 280, PR 121. Pipeline: `nextflow-runs/time-split-pfam`.
- Stands at: pilot only (126 indexes, 185 of 256 searches). No number.

## 12. Pfam pairs, other tools

**Key sentence.** We measured how well the other tools tell pairs of proteins from the same
Pfam family from pairs of different families, as the bar kmerseek has to meet.

- Pipeline: `nextflow-runs/pfam-benchmark-tools`. kmerseek itself has not been run on it.

## 13. Speed and memory

**Key sentence.** We measured how long kmerseek takes, and how much disk it uses, to index
Swiss-Prot and search 1,000 queries against it, next to DIAMOND and MMseqs2.

- Swiss-Prot, 575,748 proteins; hp_lehninger2 at k = 24, keeping one k-mer in ten.
  kmerseek PR 162.
- Search: 9.7 s, against 15 to 20 s for MMseqs2 and 65 to 80 s for DIAMOND.
- Index build: 92 to 97 s, against 23 to 28 s and 4 s.
- Index size: 2.33 GB, against 2.28 GB and 0.76 GB.

## 14. Why a two-letter alphabet could work

**Key sentence.** We asked how often related proteins keep the same hydrophobic or polar
class at aligned positions, and so how long a shared two-letter k-mer can be expected to be.

- Pfam seed alignments, pairs at 20 to 30% identity. Notebooks 230, 245, 273, 274, 278;
  PRs 54, 99, 100, 101, 119.
- Result: 73.9 of 100 aligned positions agree, against 51.4 by chance. The two-letter
  alphabet carries 0.162 bits per aligned position, the 20 amino acids 0.251, and no
  alphabet beats BLOSUM62 (0 of 108 scorings).
- Result: the longest run of agreeing positions averages 12.0 residues, and no alphabet
  shares a k-mer along the alignment in more than 5.6% of these pairs.

## What has not been run, and what stops it

Checked on Sherlock on 2026-12-03.

| Run | Stops it |
|---|---|
| kmerseek 0.5.0 on section 1, pilot then full (PR 226) | Pilot submitted 2026-12-03 (jobs 54574157 exact, 54574160 extended) after the inputs deleted by Sherlock's scratch clean-up were restored from the laptop. The Swiss-Prot flat file and Pfam-N table were not restored, so it scores against Pfam only. The full run waits for the pilot. |
| Rescoring the other tools with the corrected rule, the unfinished part | Needs the Swiss-Prot flat file and Pfam-N table restored first. |
| DisProt full run (section 7) | Stopped at 716 of 1,353 tasks; the cause was never looked up. |
| Pfam added later, full run (section 11) | Pilot not read yet. |
| Section 10 at five taxonomic levels (species, genus, family, order, class) | Not planned in detail yet: the earlier run removed the class only. |
| SCOPe40 below the shortest planned k (section 9) | 47 searches left; kmerseek 0.4, so a rerun on 0.5.0 would replace it. |
