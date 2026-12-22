**Figure 1. Hydrophobic–polar patterns persist at low sequence identity.**

**a, Kmerseek identifies a conserved biochemical pattern in CED-9 and BCL2.** (1) Kmerseek converts amino acid sequences into hydrophobic (H, orange) and polar (P, light blue) classes using the Lehninger alphabet. CED-9 is the query and BCL2 is a target in the searched database. The first ten residues of each protein illustrate the conversion. (2) An exact 17-residue HP match (light pink fill) at CED-9 163–179 and BCL2 139–155 initializes extension in both directions. The pink line is the HP match score, and pink arrowheads show the direction of extension. Each class match increases the score by one and each mismatch decreases it by two. Extension stops when the score falls eight points below its maximum in that direction (dotted lines). Open circles indicate the endpoints that maximize the score. The bar under the trace marks the kept region: the seed filled, the extension outlined. Black outline boxes on both amino acid rows and below the alignment mark the 20 residues of each BH1 motif. (3) The resulting 26-residue region spans CED-9 residues 163–188 and BCL2 residues 139–164. Black outline boxes mark the 20-residue BH1 motifs annotated by UniProt in CED-9 (160–179) and BCL2 (136–155). The pink-filled seed covers the final 17 residues of each motif. The outlined extension adds nine residues beyond each motif. The grey band connects the kept regions. Of the 26 positions, 24 share their biochemical class and five share their amino acid identity. Coordinates are one-based and inclusive.

**b, Amino acid frequencies determine how much information each letter carries.** Four representative alphabets from the 24 evaluated in this study ([Supplementary Fig. S1]). Colored boxes group amino acids represented by the same letter. Vertical bars indicate mean information per letter, calculated as Shannon entropy,

$$
H=-\sum_i p_i\log_2 p_i,
$$

where $p_i$ denotes the frequency of letter $i$ after alphabet reduction. The uniform reference assigns each standard amino acid a probability of 0.05 before reduction. Swiss-Prot frequencies derive from 209,008,777 standard residues in release 2026_03. [Database frequencies include UniRef100, UniRef90, UniRef50, Swiss-Prot, BFD and the human reference proteome, with releases specified in Methods.]

**c, Longer k-mers compensate for the information lost through alphabet reduction.** Lines indicate mean information per k-mer, calculated as $kH$ under an independent-residue model using Swiss-Prot frequencies. The horizontal dashed line marks the mean information carried by a seven-residue Protein20 k-mer (29.18 bits). Points indicate the nearest integer k-mer length for each alphabet. Cys2 reaches the reference value at about 276 residues, beyond the plotted range.

**[d, Calibration of three E-value models against unrelated protein sequences.]** [Observed background matches per query as a function of the nominal E-value threshold for raw run, step-adjusted run and Karlin–Altschul scoring in Kmerseek v0.6. The dashed diagonal indicates perfect calibration. Values above the diagonal indicate more background matches than expected, and values below indicate fewer. Shading indicates X. All three methods use identical query sequences, target sequences and search configurations.]

---

## Author notes for the current v14 artwork

Square brackets mark provisional manuscript text. The current artwork uses the following descriptions for the unfinished panels.

**a**, The legend describes panel a as drawn in [Figure1a-v15.svg](Figure1a-v15.svg). The full v14 figure still shows the older panel a, with a yellow seed and no arrowheads.

**b**, The human column uses published frequencies from Košmrlj et al. (2008), Table S1. Blank columns indicate pending UniRef and BFD calculations.

**d**, Observed counts divided by nominal expectations (dashed line at 1). Left, median across 22 Kmerseek v0.5.0 SCOPe40 search settings with both score types available. At each cutoff E, different-fold hits with a finite score ≤ E were divided by 5,713 × E separately for each statistic. The two statistics can score different subsets of hits within a setting. Different folds serve as a proxy for unrelated pairs. Right, in a separate v0.6 exact-search experiment, 25 BCL-2 test proteins were queried against 500 dipeptide-shuffled decoys. Excluding each query’s own 20 shuffles leaves a nominal expectation of 25 × (480/500) × 10 = 240 pairs per alphabet at E ≤ 10. Dark grey bars show raw run counts and white bars show step-adjusted run counts, relative to 240 under region-length-scaled composition. The experiments use different controls and do not measure a version effect.
