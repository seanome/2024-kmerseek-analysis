# kmerseek benchmarks: Methods headers and key sentences

Written 2026-12-03. One entry per benchmark tried so far. Each has the header it would take
in the Methods, one key sentence saying what it tested, the data and tools, and where it
stands. Numbers come from the pull requests and notebooks named in each entry and from
`data/paper_map.json`; none was re-computed for this file.

![What each benchmark tests](../figures/benchmark_tests_all.png)

**Figure.** What each benchmark tests, seven drawings shown together. Each is also saved on
its own as `figures/benchmark_tests_<name>.svg` and `.png`, to become panel a of that
benchmark's figure. Each title is the question the test asks, with the data set named under
it. A protein is a line and a domain or motif is a box. Blue is a label the search can see
in the database, orange is what the search matched or predicted, green is the known answer,
hidden during the search. The prediction and the known answer are two lines of the same
protein, and a grey band marks the residues they share. Grey arrows only show the order of
steps. Five drawings are illustrative examples, not results. The drawing of the five searches
with relatives removed shows a planned test, not yet run. Only the speed drawing shows
measurements. Drawn by
`scripts/make_benchmark_test_drawings.py`.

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
| 7. Disordered regions (DisProt) | Does it still rank related proteins first when the query is disordered? | Run stopped part-way |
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

- ELM is the Eukaryotic Linear Motif resource (elm.eu.org). Downloaded 2026-09-24: 4,277
  motif instances in 353 classes, 4,047 of them marked "true positive" (supported by
  experiments).
- Queries: the 1,303 human proteins that carry one of the 2,160 usable instances. An instance
  is usable when it lies inside the Quest for Orthologs 2020_04 human sequence and its class
  pattern still matches there.
- Targets: the nine Quest for Orthologs proteomes, whole proteins. Nothing was cut out or
  padded: the motif was never searched on its own.
- A match is right when its region on the human protein holds 80% or more of the motif's
  residues. A second check asks whether the match also lands where the motif sits on the
  human protein's one-to-one ortholog.
- Separate from the search, the 10 residues on each side of a motif were compared between
  human and ortholog, to see whether the surroundings are conserved enough to share a k-mer.
- Notebooks 250 and 253; PRs 51, 58, 69, 71, 72. The code is on the branch
  `olgabot/elm-cover-all-species`, not on `main`.
- Result: kmerseek places no motif that all the other tools miss.

## 7. Disordered regions (DisProt)

**Key sentence.** We asked whether kmerseek still ranks related proteins first when the
query protein is disordered, where a structure-based tool has no fixed structure to match.

- Queries: human proteins in DisProt, put in three groups by their mean disorder score:
  ordered (under 0.2), partly disordered (0.2 to 0.5) and disordered (over 0.5).
- Whole proteins are searched. A hit is right when it shares a Pfam family with the query.
  Each group gets its own precision-recall score.
- The scoring does not read where on the protein a match fell, so it cannot say whether the
  disordered segment itself was matched (`nextflow-runs/disprot-benchmark/bin/evaluate_disprot_benchmark.py`).
  An earlier version of this section and its drawing described a function label moved onto
  a disordered region; that is not what the pipeline does.
- Notebook 251; PRs 53, 115.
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
- Proteins each level takes out of Swiss-Prot, counted on the laptop copy of the flat file
  dated 2025-07-03 (572,970 entries; `data/swissprot_clade_counts/clade_counts_ten_species.json`).
  The species column is the species itself, subspecies and strains included. Each later
  column is what that level removes on top of the one before.

  | Query species | species | + genus | + family | + order | + class | Class removed |
  |---|---|---|---|---|---|---|
  | human | 20,418 | 0 | 3,557 | 3,214 | 40,704 | Mammalia (67,893) |
  | mouse | 17,237 | 51 | 8,343 | 1,568 | 40,694 | Mammalia (67,893) |
  | chicken | 2,309 | 2 | 233 | 28 | 610 | Aves (3,182) |
  | zebrafish | 3,351 | 9 | 17 | 274 | 2,019 | Actinopterygii (5,670) |
  | ciona | 28 | 2 | 0 | 4 | 86 | Ascidiacea (120) |
  | fly | 3,822 | 2,315 | 13 | 1,215 | 2,636 | Insecta (10,001) |
  | worm | 4,489 | 598 | 7 | 304 | 0 | Chromadorea (5,398) |
  | yeast | 7,924 | 56 | 3,440 | 0 | 81 | Saccharomycetes (11,501) |
  | arabidopsis | 16,396 | 42 | 1,139 | 94 | 20,501 | Magnoliopsida (38,172) |
  | ecoli | 23,267 | 703 | 23,548 | 15,859 | 60,132 | Gammaproteobacteria (123,509) |

  The genus level is kept as a fifth level (Olga, 2026-12-03). It removes almost nothing
  more than the species for human (0), mouse (51), chicken (2), zebrafish (9), *Ciona* (2),
  yeast (56) and *Arabidopsis* (42), but a lot for fly (2,315, the other *Drosophila*
  species), worm (598) and *E. coli* (703). The family level matters most for mouse (8,343,
  mainly rat), yeast (3,440) and *E. coli* (23,548).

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
| kmerseek 0.5.0 on section 1, pilot then full (PR 226) | The inputs deleted by Sherlock's scratch clean-up were restored from the laptop on 2026-12-03. The first pilot jobs (54574157 exact, 54574160 extended) stopped at once: `main.nf` defined two functions twice. That is fixed on PR 226, but the next try (job 54574502) stopped too: the nine target proteomes and their Pfam tables had also been deleted. The proteomes were copied back and the tables rebuilt on Sherlock from the Pfam 38.2 regions file. A fourth try (job 54588785) stopped because the scoring step reads the Pfam table of every proteome, not only the nine targets, so all proteomes were copied back and all 77 tables rebuilt. Both pilots then finished (exact, job 54609229; extended, job 54709185). Best Fmax over 998 human queries, each the best of the four pilot settings and picked after scoring, so the four numbers are not one search: mouse 0.59 exact and 0.76 extended (both hp_thomas_dill2, k = 30), zebrafish 0.23 exact (hp_thomas_dill2, k = 30) and 0.54 extended (dayhoff6, k = 9; hp_thomas_dill2, k = 30 gives 0.47 there) (`tables/midi_plus_05_exact_pilot_fmax.csv` on PR 226). The Swiss-Prot flat file and Pfam-N table were not restored, so the runs score against Pfam only. The full exact run (79 settings, nine species) was submitted on 2026-12-04 as job 54715550 and its head job started three minutes later. The full extended run has not been launched. |
| Rescoring the other tools with the corrected rule, the unfinished part | Needs the Swiss-Prot flat file and Pfam-N table restored first. |
| DisProt full run (section 7) | Stopped at 716 of 1,353 tasks; the cause was never looked up. |
| Pfam added later, full run (section 11) | Pilot not read yet. |
| Section 10 at five taxonomic levels (species, genus, family, order, class) | Not planned in detail yet: the earlier run removed the class only. |
| SCOPe40 below the shortest planned k (section 9) | 47 searches left; kmerseek 0.4, so a rerun on 0.5.0 would replace it. |
