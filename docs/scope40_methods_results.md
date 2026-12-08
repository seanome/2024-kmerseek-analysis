# SCOPe40: Results and Methods draft

Draft of 2026-12-04, single searches moved to kmerseek 0.5.0 and 0.5.1 on 2026-12-08. Every
number in the first three Results paragraphs is in `tables/scope40_results_section_auc.tsv` or
`tables/scope40_results_section_identity_bands.tsv`, both written by
`scripts/make_scope40_results_figure.py --collect`. Single searches are kmerseek 0.5.0 (PR 229),
with the 20-letter alphabet from 0.5.1, because 0.5.0 did not extend its regions (kmerseek
PR 171) and 0.5.1 changes no other alphabet. The eight searches combined, the identity bands
and the shuffled queries are still kmerseek 0.4.0 (PR 107, notebook 277) and are marked so;
their 0.5.1 run is `make run-v051-combine-lowk-both-sbatch` (PR 229). The last section lists
what has to be settled before this text goes into the manuscript.

## Results

### kmerseek ranks half as many SCOPe40 family members first as MMseqs2 does, and almost none below 20% identity

SCOPe40 asks whether a search ranks a domain's known relatives above unrelated domains. It is
the test Foldseek and MMseqs2 report, so it places kmerseek next to an aligner that reads
sequence and one that reads structure. We searched all 15,177 SCOPe 2.08 domains (clustered at
40% identity) against each other with kmerseek 0.5, in 23 alphabets and 1,696 searches. For
each query we counted the share of its relatives ranked above the first hit from a different
fold, out of all its relatives in the database (higher is better; 1 means every relative ranks
first). The best single search, a 12-letter alphabet at k = 5 (sdm12), reached a mean of 0.171
for same-family pairs, against 0.403 for MMseqs2, 0.805 for TEA and 0.817 for Foldseek (Fig. Xa).
TEA reads sequence only: it rewrites each sequence in letters learned from a protein language
model and then aligns those. A 17-letter alphabet (hsdm17, k = 4) reached 0.168 and the full
20-letter alphabet 0.133 (k = 4). Three of the four best alphabets have 12 or 17 letters, and
the fourth has six (dayhoff6, k = 6, 0.143). The best two-letter hydrophobic/polar alphabet
(hp_thomas_dill2, k = 16) reached 0.050, an eighth of MMseqs2. For pairs in the same
superfamily but different families the best single search reached 0.072 (hsdm17, k = 4),
against 0.172 for MMseqs2 (Fig. Xb). These values need short k-mers. For each of the 19
alphabets of our proteome search against Swiss-Prot, the highest value was at the shortest
k-mer searched. At the k-mer lengths of that proteome search, whose k-mers carry about 25 bits
(k = 6 in the 20-letter alphabet, k = 9 in sdm12), the best search reached 0.046 (mmseqs12,
k = 8), sdm12 fell from 0.171 to 0.037 and hp_thomas_dill2 (k = 26) from 0.050 to 0.010 (open
circles in Fig. Xa). At about 29 bits per k-mer the best was 0.022 (20-letter alphabet,
k = 7). On this test one kmerseek search finds about 40% of what MMseqs2 finds at its best
k-mer length and about 11% at the k-mer lengths of the proteome search, and no
hydrophobic/polar alphabet comes near an aligner.

_The next two paragraphs and panel c are still kmerseek 0.4.0. They change when the eight
searches have been combined with 0.5.1, with real and with shuffled queries._

Alphabets differ in which relatives they find. We took, for each query-target pair, the
smallest E-value over the eight best searches (one each from seven alphabets of 6 to 20 letters
and one hydrophobic/polar alphabet). This combined list reached 0.193 for same-family pairs and
0.086 for pairs in the same superfamily but different families, against 0.149 and 0.062 for the
best single search of 0.4.0 (Fig. Xa,b). That is 48% and 50% of MMseqs2 (0.403 and 0.172), and 24% and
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

![SCOPe40: kmerseek against Foldseek, TEA and MMseqs2](../figures/scope40_results_section_kmerseek_vs_foldseek_tea_mmseqs2.png)

**Figure X. kmerseek finds half as many SCOPe40 relatives before the first false positive as
MMseqs2, and finds them only above 20% identity.** Query set and target database are the same
15,177 SCOPe 2.08 domains at 40% identity, searched all against all. **a**, Same-family
pairs: for each of 5,713 queries, the share of its family members in the database ranked above
its first hit from a different fold, averaged over queries (0 to 1, higher is better). Orange
square, Foldseek on the domain structures; purple square, TEA on the sequences, rewritten in
letters from a protein language model; green square, MMseqs2 on the sequences; all three from
the per-query files of the TEA benchmark. Blue circles, one kmerseek search per
alphabet (0.5.0; the 20-letter alphabet 0.5.1), at the k-mer length and mismatch penalty C
with the highest value in **a**, grouped by alphabet size. Open blue circles, the same
alphabet at the k-mer length of our proteome search against Swiss-Prot whose k-mers carry
about 25 bits (as many as k = 6 in the 20-letter alphabet), at the penalty with the highest
value in **a**; 19 of the 23 alphabets were in that search. Blue diamond, the smallest E-value
per pair over eight kmerseek 0.4.0 searches
(hsdm17 k = 4, sdm12 k = 5, mmseqs12 k = 5, protein20 k = 4, dayhoff6 k = 6, uniprot18 k = 4 and
wass14 k = 4 at C = c_max; hp_thomas_dill2 k = 16 at C = 2). **b**, The same searches for
pairs in the same superfamily but different families. **c**, The eight 0.4.0 searches combined:
the percentage of structure-aligned domain pairs ranked above the query's first different-fold
hit, by the share of identical residues over the aligned columns. Filled diamonds, same-family
pairs (n = 12,600; 7,904; 3,972; 576; 18 from left to right). Open diamonds, same superfamily
and different family (n = 22,410; 4,892; 2,072; 314; 2). Grey triangles, same-family pairs
with every query shuffled (dipeptide counts kept), the chance level. hp_thomas_dill2 groups
residues as hydrophobic (ACFILMVWY) and polar (DEGHKNPQRST).

### At one false positive per query kmerseek finds 0.18 of a domain's family, and its E-value is within about 3-fold of the measured count

The score above stops at each query's first false positive, so it says nothing about a list
cut at one score for every query, which is how an E-value threshold is used. We therefore also
counted false positives directly (kmerseek 0.5.0; PR 232). We pooled the hits of all 5,713
queries, cut the pooled list at each score, and divided the number of different-fold hits above
the cut by 5,713. This is an E-value measured on the benchmark: the number of wrong hits a
query returns at that cut, in the same unit for every tool. At one different-fold hit per query
the best kmerseek search (sdm12, k = 5) had found 0.176 of each query's family members, the
eight searches combined 0.219, MMseqs2 0.324, TEA 0.404 and Foldseek 0.727 (Fig. Ya). At 0.1
per query the values were 0.146, 0.184, 0.300, 0.197 and 0.449; at 10 they were 0.215, 0.269,
0.344, 0.579 and 0.819. From 0.1 to 10 different-fold hits per query kmerseek stays below
MMseqs2, and allowing a hundred times more false positives adds 0.07 to its family share.
The order is not the same everywhere: below 0.02 different-fold hits per query the best
kmerseek search finds more family members than TEA (0.123 against 0.117 at 0.01), and above
about 300 the eight searches combined pass MMseqs2, whose hit list ends at 177.

The count also tests kmerseek's own E-value. kmerseek reports the Karlin-Altschul E-value of
an extended region when it has one, and otherwise the E-value of the longest exact run. At a
reported region E-value of 1, kmerseek returned 0.33 to 0.67 different-fold hits per query in
21 of 23 searches (Fig. Yb), so the reported value overstates the measured count by 1.5- to
3-fold. Two searches were further off: the 20-letter alphabet at k = 4 returned 0.12, and
gbmr4 at k = 13 returned none (0.01 at a reported E-value of 10). The run E-value taken alone
was less even: at a reported value of 1 it returned 0.12 different-fold hits per query for the
20-letter alphabet and 0.99 for the four-letter gbmr4, a 9-fold spread; alphabets with more
letters mostly return fewer (rank correlation -0.83 over 24 searches, which also differ in k). Ranking the same hits by another column found fewer family members at one different-fold
hit per query: 0.173 by region E-value, 0.082 by summed TF-IDF (a score that gives rare k-mers
more weight), 0.041 by the Poisson P value of the whole query and 0.027 by the Jaccard index
(hsdm17, k = 4; Supplementary Fig. Y1). The Poisson P values are exactly 0 for many hits, and
tied hits are ordered with false positives first, which counts against those two columns. Of
the nine columns tested, in two searches, the region E-value found the most family members
(the bit score is within 0.005), and across alphabets it means the same number of false
positives to within about 3-fold.

### Figure Y

![SCOPe40: share of relatives found against different-fold hits per query](https://raw.githubusercontent.com/seanome/2024-kmerseek-analysis/d09b7253caa9b87225537ad990cd42ec3b287a6f/figures/scope40_fp_per_query_tools_and_kmerseek_v050.png)

**Figure Y. Between 0.1 and 10 false positives per query, kmerseek finds fewer SCOPe40
family and superfamily members than MMseqs2, TEA or Foldseek.** Query set and target database are the same 15,177
SCOPe 2.08 domains at 40% identity. For each tool the hits of 5,713 queries were pooled and
sorted by score. x axis, hits to a different fold at or above a score cut, divided by 5,713
(spaced by ratio: the step from 0.1 to 1 takes as much room as the step from 1 to 10). y axis,
the share of each query's relatives at or above the same cut, averaged over the 5,713 queries
(0 to 1, higher is better). **a**, Family members. **b**, Same superfamily, different family.
**c**, Same fold, different superfamily. Thick lines, Foldseek, TEA, 3Di and MMseqs2 ranked
by bit score, and Foldseek-TM ranked by TM-score. Thin lines, 24 kmerseek 0.5.0 searches,
coloured by the number of letters in the alphabet: 23 ranked by region E-value and one exact
search (20 letters, k = 4) ranked by the Jaccard index.

![kmerseek's reported E-value against the measured different-fold hits per query](https://raw.githubusercontent.com/seanome/2024-kmerseek-analysis/d09b7253caa9b87225537ad990cd42ec3b287a6f/figures/scope40_reported_evalue_against_measured_kmerseek_v050.png)

**Figure Yb (panel or supplement, to decide). kmerseek's region E-value is within about 3-fold of
the false positives it returns in 21 of 23 searches.** One line per kmerseek 0.5.0 search.
x axis, a cut on the reported E-value. y axis, different-fold hits per query with a reported
E-value at or below the cut. Black diagonal, reported equals measured; grey band, within
2-fold. **a**, The region E-value. **b**, Only regions with a Karlin-Altschul E-value. **c**,
Only the E-value of the longest exact run.

Supplementary figures, in PR 232: `figures/scope40_fp_per_query_by_score_column_kmerseek_v050.png`
(nine ranking columns) and `figures/scope40_fp_per_query_eight_searches_merged_kmerseek_v050.png`
(the two ways of combining eight searches).

## Methods

### SCOPe40 benchmark

**Domains.** We used the ASTRAL SCOPe 2.08 domain sequences filtered at 40% identity
(`astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa`): 15,177 domains in 4,703 families, 2,065
superfamilies and 1,257 folds, from all seven classes (a to g). The same file was the query
set and the target database. A domain's match to itself was dropped.

**kmerseek searches.** We ran kmerseek 0.5.0 (tag v0.5.0, container `olgabot/kmerseek:0.5.0`)
for 22 alphabets and kmerseek 0.5.1 (`olgabot/kmerseek:0.5.1`) for the 20 amino acids. 0.5.0
did not extend 20-letter regions past their exact k-mer run; 0.5.1 fixes that and changes no
other alphabet. Each index kept every k-mer (`--scaled 1`). We tested 23
alphabets: eight with two or three letters built on a hydrophobic/polar split, eight with 4 to 8
letters, six with 12 to 18 letters, and the 20 amino acids. Each alphabet was searched at
every k-mer length in a range chosen for it beforehand from the number of bits per k-mer
(notebook 274). Twenty alphabets were also searched at one and two residues shorter, never
under 15 bits per k-mer (k x log2 of the number of letters). That gave 300 alphabet and k-mer length pairs. Each
pair was searched with exact k-mer matching and with ungapped extension at up to five
mismatch penalties C: c_min, 1.1 x c_min, c_opt, c_max and C = 2 (defined in PR 107;
funcgroups8 has no c_opt or c_max). The give-up margin of the extension (BLAST calls this the
X-drop) was 4 x C, and neighbouring extended segments were chained when at most 30 residues
apart and shifted by at most 10. All other options were kmerseek's defaults: at least 2 shared
k-mers, query P value at most 0.05, region score at least 1.3. In total 1,696 searches ran:
300 exact and 1,396 with extension. For 625 of the 1,396 kmerseek could not fit the E-value
statistics for that alphabet, k-mer length and penalty. Those searches still ran, and their
hits carry the E-value of the longest exact run; the best of them scored 0.040 for same-family
pairs (hsdm17, k = 7, C = c_min). The eight searches combined, the identity bands and the
shuffled queries below are from kmerseek 0.4.0 (tag v0.4.0, container
`olgabot/kmerseek:0.4.0-rc5`), with the same options.

**k-mer lengths of the proteome search.** The Botryllus proteome search against Swiss-Prot
(2026-10-28) used 19 of these alphabets, each at two k-mer lengths: the k whose k-mers carry
about as many bits (k x log2 of the number of letters) as 20-letter k-mers of length 6 (24.4
to 27.6 bits) and of length 7 (28.5 to 31.0 bits). The 38 pairs are in
`tables/botryllus_proteome_search_ksizes.tsv`. All 38 are among the 300 pairs searched here,
so no search was added. For each pair we report the search with the highest same-family value
over its mismatch penalties, as for the best k-mer length.

**Ranking.** Hits of an extension search were ranked by the region E-value, smallest first
(for a search without a fit, the E-value of the longest exact run).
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

**False positives per query.** For each tool the hits of the 5,713 scored queries were pooled
into one list and sorted by score, with a different-fold hit placed before a true positive of
the same score. For each number N of different-fold hits we cut the list just before
different-fold hit N + 1 and recorded N divided by 5,713, and the mean over the 5,713 queries
of the share of each query's true positives above the cut (the weights and the three levels are those of the score
above). We report the share at 0.1, 1 and 10 different-fold hits per query. Foldseek,
Foldseek-TM, TEA, 3Di and MMseqs2 were run on our domain file for this (PR 230) and ranked by
bit score (Foldseek-TM by TM-score); kmerseek 0.5.0 was ranked by region E-value, and its
exact search by the Jaccard index. Bit scores are whole numbers, so many hits tie: placing
true positives first among ties instead would raise MMseqs2's family values by 0.006 to
0.008 and Foldseek's and TEA's by 0.001 to 0.003. kmerseek's E-values almost never tie. A hit to a different fold counts as
false even if the two domains are in truth related.

**Reported against measured E-value.** For each kmerseek search and each reported E-value from
1e-12 to 1e4 (four values per factor of 10) we counted the different-fold hits with a region
E-value at or below it and divided by 5,713. We did this for all hits, for hits with a
Karlin-Altschul E-value only, and for the run E-value of every hit. kmerseek's reported
E-value is used in this paper to rank hits; statements about the number of false positives
use the measured count.

**Combining searches by measured count.** To check that the combined list does not depend on
E-values being on one scale across alphabets, we repeated the combination with each hit's
reported E-value replaced by the different-fold hits per query its own search returns at that
E-value. The domains were split at random into two halves, and a query in one half took its
counts from the queries of the other half. Over three random splits the combined family score
(kmerseek 0.5.0) was 0.2085, 0.2087 and 0.2084, against 0.2104 with reported E-values, and the
superfamily score 0.094 to 0.095 against 0.096. We kept the reported E-value.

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
| kmerseek 0.4.0, smallest E-value of 8 searches | 0.193 | 0.086 | 0.0001 |
| the same, shuffled queries (0.4.0) | 0.00006 | 0.00008 | 0.00004 |
| kmerseek 0.5.0 sdm12, k = 5, C = c_max (best single search) | 0.171 | 0.071 | 0.0002 |
| kmerseek 0.5.0 hsdm17, k = 4, C = c_max | 0.168 | 0.072 | 0.0002 |
| kmerseek 0.5.0 mmseqs12, k = 5, C = c_max | 0.157 | 0.063 | 0.0002 |
| kmerseek 0.5.0 dayhoff6, k = 6, C = c_max | 0.143 | 0.057 | 0.0001 |
| kmerseek 0.5.1 protein20, k = 4, C = c_max | 0.133 | 0.053 | 0.0001 |
| kmerseek 0.5.0 hp_thomas_dill2, k = 16, C = 2 (best hydrophobic/polar) | 0.050 | 0.021 | 0.0001 |
| **At the k-mer lengths of the proteome search, about 25 bits per k-mer** | | | |
| kmerseek 0.5.0 mmseqs12, k = 8, C = c_max (best of the 19 alphabets) | 0.046 | 0.008 | 0.00003 |
| kmerseek 0.5.1 protein20, k = 6, C = c_max | 0.045 | 0.008 | 0.00002 |
| kmerseek 0.5.0 sdm12, k = 9, C = c_max | 0.037 | 0.006 | 0.00001 |
| kmerseek 0.5.0 hp_thomas_dill2, k = 26, C = c_opt | 0.010 | 0.002 | 0.000003 |
| **About 29 bits per k-mer** | | | |
| kmerseek 0.5.1 protein20, k = 7, C = c_opt (best of the 19 alphabets) | 0.022 | 0.003 | 0.000001 |

The same searches in kmerseek 0.4.0, as in the draft of 2026-12-04: hsdm17 0.149 and 0.062
(then the best single search), sdm12 0.148, protein20 0.127 and 0.051, hp_thomas_dill2 0.048
and 0.019. All 23 alphabets are in `tables/scope40_results_section_auc.tsv` and Fig. Xa,b.
The rows at the proteome-search k-mer lengths, all 38, are in the same table: column
`k_choice` says how each row's k was picked.

- kmerseek 0.5.0 rows: `~/data/scope/results-scope40-alphabet-ksize-v050/scope40_v050_auc.tsv`
  (sha256 3c116ea7..., Sherlock head job 55038462, ended 2026-12-08), column `auc_ref_db`;
  its protein20 rows are not used.
- kmerseek 0.5.1 row: `~/data/scope/results-scope40-alphabet-ksize-v051-protein20/scope40_v051_auc.tsv`
  (sha256 f613392f..., head job 55162377, 2026-12-08).
- 0.4.0 values: `results-scope40-alphabet-ksize-v040-full-identity/scope40_v040_auc.tsv`
  (sha256 076d0cc8..., 1,520 searches, head job 47646307, 2026-10-13). Search by search,
  0.5.0 against 0.4.0 is in PR 229.
- Combined rows: `results-scope40-alphabet-ksize-v040-combine-lowk` and
  `...-combine-lowk-shuffled-k2-seed1` (head jobs 47944803 and 47944861, 2026-10-15).
- Foldseek, TEA and MMseqs2: column means of
  `data/tea_scope40_rocx_files/{foldseek,tea_all,mmseqs}.rocx` over the 5,713 queries of `foldseek.rocx`.
- Recomputed for this draft on 2026-12-04 from those files; each value matches notebook 277
  (sections 6, 7 and 9) and `tables/277_scope40_combined_lowk_auc.tsv` on the PR 107 branch.

### False positives per query (kmerseek 0.5.0, PR 232)

Mean share of each query's family members found, pooled list of 5,713 queries (higher is better).

| Tool or search | 0.1 different-fold hits per query | 1 | 10 |
|---|---|---|---|
| Foldseek | 0.449 | 0.727 | 0.819 |
| TEA sensitive | 0.197 | 0.404 | 0.579 |
| MMseqs2 | 0.300 | 0.324 | 0.344 |
| kmerseek, smallest reported E-value of 8 searches | 0.184 | 0.219 | 0.269 |
| kmerseek, smallest measured count of 8 searches (seed 1) | 0.181 | 0.217 | 0.268 |
| kmerseek sdm12, k = 5, C = c_max (best single search in 0.5.0) | 0.146 | 0.176 | 0.215 |
| kmerseek hsdm17, k = 4, C = c_max | 0.143 | 0.173 | 0.210 |
| kmerseek hp_thomas_dill2, k = 16, C = 2 | 0.039 | 0.055 | 0.075 |

Sensitivity up to the first false positive from the PR 232 tables, kmerseek 0.5.0: sdm12
k = 5, 0.171 family and 0.075 superfamily; hsdm17 k = 4, 0.168 and 0.076; eight searches by
reported E-value, 0.210 and 0.096 (protein20 not extended). The superfamily values differ from
the first table (0.071 and 0.072); see item 5a below.

- `tables/scope40_fp_per_query_at.tsv`, `tables/scope40_evalue_check.tsv` and
  `tables/scope40_merge_measured_summary.tsv` on the PR 232 branch (Sherlock array 55164952 and
  job 55165134, 2026-12-08).
- The MMseqs2 values here are from our own run on the 15,177-domain file (PR 230), not from the
  TEA benchmark's file used in the first table.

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
5. **The eight searches combined are still kmerseek 0.4.0.** Single searches (first Results
   paragraph, circles of Figure X), the false-positives-per-query text and Figure Y are 0.5.0,
   with protein20 from 0.5.1 in Figure X. The second and third Results paragraphs, the
   diamonds of Figure X and panel c are 0.4.0. `make run-v051-combine-lowk-both-sbatch`
   (PR 229) runs the eight searches and combines them with 0.5.1, with real and with shuffled
   queries; then `make_scope40_results_figure.py` reads those two folders and the two
   paragraphs are rewritten. PR 232's 0.210 for the eight searches is from 0.5.0, where the
   protein20 list was not extended, so it is not used here.
5a. **Two superfamily values for one search.** For hsdm17 k = 4 the pipeline's score table
   gives 0.072 (used here) and the PR 232 table gives 0.076; for sdm12 k = 5, 0.071 and 0.075.
   Family values agree (0.168 and 0.171). Not looked into.
5b. **protein20 in 0.5.1 has no E-value fit at the two smallest penalties** for k = 4 to 6,
   where 0.4.0 had one. Not looked into; these are not the best protein20 searches.
6. **How the 38,267 identity pairs were sampled** (notebook 230) needs one sentence in the
   Methods; this draft did not check it.
7. **References to resolve against the source, not from memory:** SCOPe 2.08, Foldseek,
   MMseqs2, the TEA benchmark, US-align.
8. **Figure number and placement**, and whether panel c belongs here or in a supplementary
   figure.
9. **gbmr4, k = 13 reports E-values far too large** (no different-fold hit at a reported
   E-value of 1; about 1,000-fold off at a measured count of 0.01 and about 100-fold at 1). Not looked into; it is not one of the eight combined searches.
10. **Whether the reported-against-measured figure is a panel of Figure Y or a
   supplementary figure.**
