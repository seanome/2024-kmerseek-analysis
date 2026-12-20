# Hydrophobic–polar patterns persist at low sequence identity

## Working thesis

Proteins can preserve biochemical patterns even after most amino acid identities have changed.

## Key-sentence outline

1. CED-9 and BCL2 preserve 92% hydrophobic–polar agreement across a region sharing only 19% amino acid identity.
2. Hydrophobic–polar encoding approximately doubles chance-corrected agreement across 37,085 divergent Pfam protein pairs.
3. Eight hydrophobic–polar alphabets agree on 15 of the 20 standard amino acids.
4. Two-letter amino acid alphabets can differ nearly tenfold in information content.
5. A 29-residue hydrophobic–polar k-mer carries approximately as much information as a seven-residue amino acid k-mer.
6. Accounting for discrete run lengths improves E-value calibration across all three alphabets tested against shuffled proteins.
7. [Accounting for local amino acid composition reduces spurious matches in low-complexity regions while preserving sensitivity.]

## Results

**CED-9 and BCL2 preserve 92% hydrophobic–polar agreement across a region sharing only 19% amino acid identity.** Kmerseek identifies this region by converting the amino acid sequences of *Caenorhabditis elegans* CED-9 and human BCL2 into a two-letter hydrophobic–polar (H/P) alphabet (Fig. 1a). The two proteins share an exact 17-residue H/P sequence within their BCL-2 homology 1 (BH1) motifs. Kmerseek extends this match by nine residues, tolerating two H/P mismatches. Across the resulting 26-residue region, 24 positions preserve their hydrophobic or polar character, although only five contain identical amino acids.

**Hydrophobic–polar encoding approximately doubles chance-corrected agreement across 37,085 divergent Pfam protein pairs.** To determine how broadly biochemical patterns persist at low sequence identity, we compared 24 amino acid alphabets across Pfam-A 38.2 seed alignments ([Supplementary Fig. S1]). Each pair shared more than 20% and at most 30% sequence identity across at least 50 aligned standard-residue positions. Reducing the number of letters increases the probability that two unrelated residues match by chance. We accounted for this effect using Cohen’s κ, which measures agreement beyond that expected from each sequence’s composition. Mean κ ranged from 0.394 to 0.463 across the eight H/P alphabets, compared with 0.199 for amino acid identity.

**Eight hydrophobic–polar alphabets agree on 15 of the 20 standard amino acids.** All eight classify alanine, phenylalanine, isoleucine, leucine, methionine and valine as hydrophobic and aspartate, glutamate, histidine, lysine, asparagine, glutamine, arginine, serine and threonine as polar ([Table 1]). The remaining five amino acids have properties that complicate their classification. Cysteine can form disulfide bonds, glycine lacks a carbon-containing side chain, and proline constrains the protein backbone. Tryptophan and tyrosine combine aromatic rings with polar functional groups. Six H/P alphabets divide all residues into two classes, while two assign cysteine to a separate class.

**Two-letter amino acid alphabets can differ nearly tenfold in information content.** The information carried by each letter depends on how frequently it occurs (Fig. 1b). The Lehninger H/P alphabet divides Swiss-Prot residues into two nearly equally abundant classes, yielding an average of 0.998 bits per letter. The Cys2 alphabet distinguishes cysteine from all other amino acids. Because cysteine accounts for only 1.39% of Swiss-Prot residues, Cys2 carries just 0.106 bits per letter. [Across UniRef100, UniRef90, UniRef50, Swiss-Prot, BFD and the human proteome, mean information content varies by X–Y% for a given alphabet.]

**A 29-residue hydrophobic–polar k-mer carries approximately as much information as a seven-residue amino acid k-mer.** Assuming independent sampling from Swiss-Prot amino acid frequencies, a seven-residue sequence carries 29.18 bits of information on average (Fig. 1c). We used this value as a reference to determine how long a k-mer must be to carry comparable information in each alphabet. Rounded to the nearest residue, Dayhoff6 needs 13 residues, Lehninger H/P 29 and Cys2 276. At 29 and 276 residues, H/P and Cys2 carry 28.93 and 29.16 bits, just short of the target; the shortest lengths that reach it are 30 and 277. Both the number of letters in an alphabet and their relative frequencies determine the length needed to reach this target.

**Accounting for discrete run lengths improves E-value calibration across all three alphabets tested against shuffled proteins.** Even k-mers carrying the same mean information can differ in their probability of occurring by chance. In a Kmerseek v0.6 exact search of 25 BCL-2 test proteins against dipeptide-shuffled decoys, step-adjusted run counts came closer than raw run counts to the expected 240 matches per alphabet at E ≤ 10 (Fig. 1d). [At an E-value threshold of one, raw run, step-adjusted run and Karlin–Altschul scoring produce X, Y and Z background matches per query, respectively.] [The best-calibrated method remains within X-fold of the expected number of matches across Y orders of magnitude.]

**[Accounting for local amino acid composition reduces spurious matches in low-complexity regions while preserving sensitivity.]** Regions enriched for particular amino acids can produce long stretches of matching biochemical classes by chance. Shorter k-mers increase the opportunity to detect divergent sequences, but also increase the frequency of background matches. [Estimating amino acid frequencies over regions of X residues reduces false positives by Y% while retaining Z% of true positives.] [This trade-off establishes the range of k-mer lengths and composition windows over which Kmerseek reliably distinguishes conserved sequence features from compositional similarity.]

## Transition to Figure 2

**Hydrophobic–polar patterns persist across divergent proteins when their corresponding residues are known.** The Pfam alignments establish which residues correspond, whereas protein annotation requires identifying these relationships directly from sequence. We therefore asked whether Kmerseek could recover evolutionary, structural and functional relationships between proteins without prior knowledge of their alignment.

## Source and scope notes for the authors

- [PR #248](https://github.com/seanome/2024-kmerseek-analysis/pull/248) contains the [24-row Pfam table](https://github.com/seanome/2024-kmerseek-analysis/blob/3f400dfd2d65393aa366459a078f30a741467b90/tables/suppfig1_24_values.csv) and [supplementary legend](https://github.com/seanome/2024-kmerseek-analysis/blob/3f400dfd2d65393aa366459a078f30a741467b90/figures/suppfig1_24_alphabets_caption.md). It retains 19 original rows and adds five. Its alphabet snapshot matches [v0.6.0](https://github.com/seanome/kmerseek/blob/defb2b072eace01bcb809e4dd525c0acf3de007e/src/rust/alphabets.rs). Confirm the supplementary numbering at assembly.
- All 37,085 pairs contribute to the aligned-run fraction for every alphabet. For Cys2 alone, expected agreement was one for 6,712 pairs, leaving 30,373 defined κ values. All eight H/P means use 37,085 pairs each. These summaries describe supplied alignments. They do not measure search recall or domain-boundary accuracy.
- The supplementary seed threshold uses collision information, −log₂ Σᵢ pᵢ². Figure 1b–c uses Shannon entropy, −Σᵢ pᵢ log₂ pᵢ. The supplementary threshold for Cys2 (690) and the Shannon-equivalent length in panel c (276) address different questions.
- [BH1 intervals](../../figures/fig1_values.json) are 160–179 and 136–155. The [extension trace](extension.tsv) uses the original seed and the v12 scoring example. BH1 is a motif. The Figure 3 transition below motivates an independent domain benchmark.
- Update the provisional database and calibration text after the [Sherlock analysis](Codex-Figure1bd-Sherlock-v12.md). The current experiments use different controls and cannot establish a version effect.


### [Transition to the domain-boundary analysis in Figure 3]

[In both CED-9 and BCL2, the seed covers the final 17 residues of the 20-residue BH1 motif. Extension adds nine residues beyond the annotated C terminus while leaving the first three motif residues uncovered. We therefore asked how often Kmerseek recovers an annotated Pfam domain and, when it does, how closely the predicted endpoints coincide with the domain boundaries.]
