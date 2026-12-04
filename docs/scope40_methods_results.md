# SCOPe40: Results and Methods draft

Draft of 2026-12-04 for the kmerseek paper. Every number below is in
`tables/scope40_results_section_auc.tsv` or `tables/scope40_results_section_identity_bands.tsv`,
both written by `scripts/make_scope40_results_figure.py --collect` from the result tables of
the kmerseek 0.4 SCOPe40 runs (PR 107, notebook 277). The last section lists what has to be
settled before this text goes into the manuscript.

## Results

### kmerseek ranks half as many SCOPe40 family members first as MMseqs2 does, and almost none below 20% identity

SCOPe40 asks whether a search ranks a domain's known relatives above unrelated domains. It is
the test Foldseek and MMseqs2 report, so it places kmerseek next to an aligner that reads
sequence and one that reads structure. We searched all 15,177 SCOPe 2.08 domains (clustered at
40% identity) against each other with kmerseek 0.4.0, in 19 alphabets and 1,520 searches. For
each query we counted the share of its relatives ranked above the first hit from a different
fold, out of all its relatives in the database (higher is better; 1 means every relative ranks
first). The best single search, a 17-letter alphabet at k = 4 (hsdm17), reached a mean of 0.149
for same-family pairs, against 0.403 for MMseqs2, 0.805 for TEA and 0.817 for Foldseek (Fig. Xa).
TEA reads sequence only: it rewrites each sequence in letters learned from a protein language
model and then aligns those. The full
20-letter alphabet reached 0.127 (k = 4). The best two-letter hydrophobic/polar alphabet
(hp_thomas_dill2, k = 16) reached 0.048, an eighth of MMseqs2. On this test the alphabets
of 12 to 20 letters lead, and no hydrophobic/polar alphabet comes near an aligner.

Alphabets differ in which relatives they find. We took, for each query-target pair, the
smallest E-value over the eight best searches (one each from seven alphabets of 6 to 20 letters
and one hydrophobic/polar alphabet). This combined list reached 0.193 for same-family pairs and
0.086 for pairs in the same superfamily but different families, against 0.149 and 0.062 for the
best single search (Fig. Xa,b). That is 48% and 50% of MMseqs2 (0.403 and 0.172), and 24% and
15% of Foldseek (0.817 and 0.574) and of TEA (0.805 and 0.583). The gain is not chance: with each query shuffled, keeping
its dipeptide counts, the same combined list scored 0.00006. Combining eight searches moves
kmerseek from about a third of MMseqs2 to half.

The relatives kmerseek ranks first are the ones that still share sequence. We split 38,267
structure-aligned domain pairs by the share of identical residues over the aligned columns
(Fig. Xc). With the eight searches combined, kmerseek ranked 77% of same-family pairs above
the first different-fold hit at 30 to 40% identity (3,055 of 3,972), 30% at 20 to 30% (2,370
of 7,904) and 2% below 20% (260 of 12,600). Pairs in the same superfamily but different
families followed the same curve (76%, 25% and 0.7%). No pair in the same fold but a
different superfamily ranked above the first different-fold hit (0 of 5,776). Shuffled queries
placed 3 of 25,070 same-family pairs there. At the fold level kmerseek scored 0.0001,
close to its shuffled queries (0.00004) and below MMseqs2 (0.0008), TEA (0.087) and Foldseek (0.102). kmerseek
therefore finds SCOPe relatives down to about 30% identity and almost none below 20%.

### Figure X

![SCOPe40: kmerseek 0.4.0 against Foldseek and MMseqs2](../figures/scope40_results_section_kmerseek_v040_vs_foldseek_mmseqs2.png)

**Figure X. kmerseek finds half as many SCOPe40 relatives before the first false positive as
MMseqs2, and finds them only above 20% identity.** Query set and target database are the same
15,177 SCOPe 2.08 domains at 40% identity, searched all against all. **a**, Same-family
pairs: for each of 5,713 queries, the share of its family members in the database ranked above
its first hit from a different fold, averaged over queries (0 to 1, higher is better). Orange
square, Foldseek on the domain structures; purple square, TEA on the sequences, rewritten in
letters from a protein language model; green square, MMseqs2 on the sequences; all three from
the per-query files of the TEA benchmark. Blue circles, one kmerseek 0.4.0 search per
alphabet, at the k-mer length and mismatch penalty C with the highest value in **a**, grouped
by alphabet size. Blue diamond, the smallest E-value per pair over eight kmerseek searches
(hsdm17 k = 4, sdm12 k = 5, mmseqs12 k = 5, protein20 k = 4, dayhoff6 k = 6, uniprot18 k = 4 and
wass14 k = 4 at C = c_max; hp_thomas_dill2 k = 16 at C = 2). **b**, The same searches for
pairs in the same superfamily but different families. **c**, The eight searches combined:
the percentage of structure-aligned domain pairs ranked above the query's first different-fold
hit, by the share of identical residues over the aligned columns. Filled diamonds, same-family
pairs (n = 12,600; 7,904; 3,972; 576; 18 from left to right). Open diamonds, same superfamily
and different family (n = 22,410; 4,892; 2,072; 314; 2). Grey triangles, same-family pairs
with every query shuffled (dipeptide counts kept), the chance level. hp_thomas_dill2 groups
residues as hydrophobic (ACFILMVWY) and polar (DEGHKNPQRST).

## Methods

### SCOPe40 benchmark

**Domains.** We used the ASTRAL SCOPe 2.08 domain sequences filtered at 40% identity
(`astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa`): 15,177 domains in 4,703 families, 2,065
superfamilies and 1,257 folds, from all seven classes (a to g). The same file was the query
set and the target database. A domain's match to itself was dropped.

**kmerseek searches.** We ran kmerseek 0.4.0 (tag v0.4.0, container
`olgabot/kmerseek:0.4.0-rc5`). Each index kept every k-mer (`--scaled 1`). We tested 19
alphabets: seven with two or three letters built on a hydrophobic/polar split, six with 4 to 8
letters, five with 12 to 18 letters, and the 20 amino acids. Each alphabet was searched at
every k-mer length in a range chosen for it beforehand from the number of bits per k-mer
(notebook 274). Sixteen alphabets were also searched at one and two residues shorter, never
under 15 bits per k-mer (k x log2 of the number of letters). That gave 256 alphabet and k-mer length pairs. Each
pair was searched with exact k-mer matching and with ungapped extension at up to five
mismatch penalties C: c_min, 1.1 x c_min, c_opt, c_max and C = 2 (defined in PR 107;
funcgroups8 has no c_opt or c_max). The give-up margin of the extension (BLAST calls this the
X-drop) was 4 x C, and neighbouring extended segments were chained when at most 30 residues
apart and shifted by at most 10. All other options were kmerseek's defaults: at least 2 shared
k-mers, query P value at most 0.05, region score at least 1.3. In total 1,520 searches ran.
kmerseek refused 472 of the 1,264 extension searches because it could not fit the E-value
statistics for that alphabet, k-mer length and penalty; these have no score and are not counted
as 0.

**Ranking.** Hits of an extension search were ranked by the region E-value, smallest first.
Exact searches have no E-value and were ranked by the Jaccard index of the two k-mer sets.
Both choices were made on this benchmark: the E-value had the highest median same-family
score over the extension searches, and the Jaccard index over the exact ones (notebook 277).

**Score.** We followed the Foldseek benchmark. For each query, a hit in a different fold is a
false positive. A true positive is a hit in the same family (family level), in the same
superfamily but a different family (superfamily level), or in the same fold but a different
superfamily (fold level). At the family and superfamily levels a hit in the same fold but a
different superfamily is ignored. A query's sensitivity is the number of true positives ranked
above its first false positive, divided by the number of true positives in the database. Tied
scores were ordered with the false positive first, which counts against kmerseek. The reported
value is the mean sensitivity over the 5,713 queries in the Foldseek and MMseqs2 files. Each
has at least one other domain in its family, in another family of its superfamily and in
another superfamily of its fold; 24 more domains of our file meet that rule and are not scored. A query with no kmerseek hit counts as 0.

**Foldseek, TEA and MMseqs2.** We did not rerun these tools. Their values are the means of the
per-query sensitivities in the TEA benchmark's result files (`foldseek.rocx`, `tea_all.rocx`,
`mmseqs.rocx`; `data/tea_scope40_rocx_files`). The 5,713 query names of the Foldseek and MMseqs2
files are all in our SCOPe 2.08 file. The TEA file lists 5,737 queries, those 5,713 and 24
more; we averaged TEA over the 5,713 (over all 5,737 its values are 0.802, 0.580 and 0.087).

**Combining searches.** For the eight searches named in Fig. X we kept each query's hits down
to its first hit from a different class, plus every same-family hit. A query-target pair
then took its smallest region E-value over the eight lists, and the merged list was scored
as above.

**Shuffled queries.** As a chance control every query was shuffled on its own, keeping its
residue and dipeptide counts (seed 1), and searched against the unshuffled database. A
shuffled query keeps its name and SCOPe labels, so every relative it ranks above its first
false positive is there by chance.

**Sequence identity of pairs.** We used 38,267 SCOPe40 domain pairs sampled and aligned by
structure with US-align (notebook 230): pairs in the same family, the same superfamily but
different families, the same fold but different superfamilies, and different folds of the same
class. Identity is the share of identical residues over the structure-aligned columns. Each
pair was scored twice, once with each domain as the query, and counted when kmerseek ranked
it above the query's first different-fold hit.

## Numbers and where each comes from

Mean sensitivity up to the first false positive over 5,713 queries (higher is better).

| Tool or search | Family | Superfamily | Fold |
|---|---|---|---|
| Foldseek (structures) | 0.817 | 0.574 | 0.102 |
| TEA (sequences, letters from a protein language model) | 0.805 | 0.583 | 0.087 |
| MMseqs2 (sequences) | 0.403 | 0.172 | 0.0008 |
| kmerseek, smallest E-value of 8 searches | 0.193 | 0.086 | 0.0001 |
| the same, shuffled queries | 0.00006 | 0.00008 | 0.00004 |
| kmerseek hsdm17, k = 4, C = c_max (best single search) | 0.149 | 0.062 | 0.0001 |
| kmerseek protein20, k = 4, C = c_max | 0.127 | 0.051 | 0.0001 |
| kmerseek hp_thomas_dill2, k = 16, C = 2 (best hydrophobic/polar) | 0.048 | 0.019 | 0.0001 |

- kmerseek rows: `~/data/scope/results-scope40-alphabet-ksize-v040-full-identity/scope40_v040_auc.tsv`
  (sha256 076d0cc8..., 1,520 searches, Sherlock head job 47646307, 2026-10-13), column
  `auc_ref_db`.
- Combined rows: `results-scope40-alphabet-ksize-v040-combine-lowk` and
  `...-combine-lowk-shuffled-k2-seed1` (head jobs 47944803 and 47944861, 2026-10-15).
- Foldseek, TEA and MMseqs2: column means of
  `data/tea_scope40_rocx_files/{foldseek,tea_all,mmseqs}.rocx` over the 5,713 queries of `foldseek.rocx`.
- Recomputed for this draft on 2026-12-04 from those files; each value matches notebook 277
  (sections 6, 7 and 9) and `tables/277_scope40_combined_lowk_auc.tsv` on the PR 107 branch.

## To settle before this goes into the manuscript

1. **The older SCOPe40 numbers are replaced.** Earlier drafts quoted kmerseek values that
   divided each query's count by the relatives kmerseek reported, not by all relatives in the
   database (0.295 for mmseqs12 k = 6 in `docs/benchmark_methods_headers.md` on PR 227; 0.864
   in older notes). Foldseek's and MMseqs2's files divide by all relatives, so those values
   were not comparable with 0.403 and 0.817. This draft uses the database count throughout.
2. **Superfamily and fold are not on the identical scale yet.** The Foldseek script divides
   superfamily and fold counts by one more than the relatives that can be found; kmerseek's
   score here divides by the relatives that can be found. The difference favours kmerseek
   slightly at those two levels. Family values are on the same scale. PR 166's
   `score_hitlist.py` scores both ways and would remove the difference.
3. **The other tools searched a slightly smaller database.** Family sizes in the TEA files
   differ from the 15,177-domain file for 38 of the 5,713 queries, superfamily sizes for 252
   and fold sizes for 1,131, by at most 5 domains. Rerunning Foldseek, TEA and MMseqs2 on our file
   (`nextflow-runs/scope40-hitlists`, PR 166) would close this.
4. **Best k, penalty and ranking column were picked on the benchmark itself.** There is no
   held-out set, which favours kmerseek. Either say so in the text or fix one setting per
   alphabet from another data set.
5. **kmerseek 0.4.0, not 0.5.0.** A rerun on 0.5.0 would replace these numbers.
6. **How the 38,267 identity pairs were sampled** (notebook 230) needs one sentence in the
   Methods; this draft did not check it.
7. **References to resolve against the source, not from memory:** SCOPe 2.08, Foldseek,
   MMseqs2, the TEA benchmark, US-align.
8. **Figure number and placement**, and whether panel c belongs here or in a supplementary
   figure.
