# Figure 1. Hydrophobic–polar patterns persist at low sequence identity

**Working draft, v14.** [Editable SVG](Figure1-v14.svg) · [SVG for Illustrator, Arial and Courier New](Figure1-v14-illustrator.svg) · [v13 vector PDF](Figure1-v13.pdf) · [Results and transition](results.md) · [Legend](caption.md) · [Remaining Sherlock work](Codex-Figure1bd-Sherlock-v12.md)

![Figure 1 with a bidirectional extension from a shared CED-9 and BCL2 seed, amino acid alphabets, information per k-mer and draft calibration panels](Figure1-v14.svg)

[PR #248](https://github.com/seanome/2024-kmerseek-analysis/pull/248) supplies the 24-alphabet Pfam alignment analysis. The [source notes](results.md#source-and-scope-notes-for-the-authors) explain the Cys2 denominator and the difference between the two information measures.

## What the panels measure

- **a** uses [the original example](../../figures/fig1_values.json) and [the two protein sequences](https://github.com/seanome/kmerseek/blob/main/docs/examples/ced9_vs_bcl2_pair_example.html). The first ten residues illustrate encoding. The score trace uses a different part of each protein, starting at CED-9 163 and BCL2 139. It applies [the explainer's extension rule](https://seanome.github.io/kmerseek/karlin_altschul_explainer.html) to a 17-mer. Black outline boxes mark the 20 BH1 residues in both sequence rows. The kept bar ends at the best scores, inside the two X-drop stops. In [panel a v15](Figure1a-v15.svg) the seed is light pink with a pink outline and the extension has a pink outline and no fill. In v14 the seed was yellow. The left and right scores both include the seed, giving 17 + 20 − 17 = 20. This is a calculation on a fixed pair. No search was launched. [Per-position trace](extension.tsv) · [v15 identity counts](Figure1a-v15-values.tsv)
- **b** uses [Swiss-Prot 2026_03](../../notebooks/363_data/swissprot_2026_03_amino_acid_counts.tsv), historical [human frequencies, Table S1](https://www.princeton.edu/~akosmrlj/pdf/2008_Kosmrlj_PNAS.pdf), and uniform input probabilities of 1/20 before grouping. The UniRef and BFD columns are deliberately blank. Refresh these and the historical human values before submission. [Preview values](Figure1b-preview.tsv)
- **c** uses the unrounded Swiss-Prot Protein20 seven-residue reference of 29.17656 bits. This explains the Cys2 length of 276 versus the human–mouse reference in [PR 214](https://github.com/seanome/2024-kmerseek-analysis/pull/214).
- **d** is provisional. The left plot uses a cutoff subset of [PR 232](https://github.com/seanome/2024-kmerseek-analysis/pull/232) in check.tsv and 22 settings with both scores available. The right plot uses the default row of the [exact-search decoy experiment](https://github.com/seanome/kmerseek/blob/defb2b072eace01bcb809e4dd525c0acf3de007e/scripts/plot_run_evalue_step_decoys.py) in decoys.tsv. The extended-search totals in kept.tsv are background only. These experiments have different controls. A matched three-score v0.6 analysis remains outstanding. [Plotted setting ratios](Figure1-v14-values.tsv)

## Rebuild

From this directory run the following commands with Python 3.12. The isolated check uses only the standard library. Full export needs Inkscape and Liberation Sans and Mono.

```sh
python verify.py
sha256sum -c history/SHA256SUMS
python figure.py
python figure.py --panel a
```

`python figure.py --panel a` writes only panel a v15: Figure1a-v15.svg, and its PDF and PNG through Inkscape (add `--svg-only` without Inkscape), plus Figure1a-v15-values.tsv. It reads the protein FASTA in data/fig1_ced9_bcl2/. Without the flag, figure.py rebuilds v14 unchanged. `python figure.py` writes the draft SVG, PDF, PNG and derived tables in the working directory. PDF timestamps can differ. The verification script checks the deterministic SVG and tables. Use the default draft path for this snapshot. The legacy two-score --v060 option requires external tables and cannot implement the proposed three-score analysis.

## Revision history

These are reconstructed design milestones. The original data products remain linked through the prior PRs. [Historical source snapshots](history/sources.zip) include the available prior scripts, input tables and prompts. Their older instructions are archival. Use the v12 brief above for future work.

| Snapshot | Change |
| --- | --- |
| [Original](history/original.svg) | Supplied raster image embedded in SVG. Pfam conservation and seed reach occupy the lower panels. |
| [v1](history/v01.svg) | Editable reconstruction with alphabet entropy, equivalent lengths and run calibration. |
| [Calibration revision](history/v01-calibration.svg) | Separate matched v0.5 score comparison and v0.6 decoy check. |
| [v2](history/v02.svg) | Three overlapping windows explain the 17 + 1 + 1 union. |
| [v3](history/v03.svg) | Start-position plot and shaded protein ribbon. |
| [v4](history/v04.svg) | Explicit coordinate subtraction and revised step labels. |
| [v5](history/v05.svg) | Paired windows and a database comparison table. |
| [v6 panel b](history/v06-panel-b.svg) | Horizontal bar layout preview. |
| [v7 analysis brief](history/v07-sherlock.md) | Literature and data-source review. No new full-figure export for v6 or v7. |
| [v8](history/v08.svg) | Three-step alignment layout. This intermediate proof had a label crossing the ribbon. |
| [v9](history/v09.svg) | Moved the label, added BFD and left unmeasured backgrounds blank. |
| [v10](history/v10.svg) | Vertical bars and uniform amino acid reference. |
| [v11](history/v11.svg) | Explicit mean information and entropy definition. |
| [v12](Figure1-v12.svg) | Ten-residue previews and an actual X-drop trace. The 19-residue exact union in earlier revisions and the 26-residue extended region answer different questions. |
| [v13](Figure1-v13.svg) | Panel a2 highlights both UniProt BH1 motifs and labels their shared 20 columns beneath the alignment. Panel a3 retains the full-protein maps. |
| [v14](Figure1-v14.svg) | One colour per meaning across all panels (Okabe-Ito): BH1 moves from a gold fill to a black outline box with no fill, the seed to yellow, the score trace to the HP pink, panel d methods to greys so alphabet colours mean only alphabets. Panel b labels the hydrophobic and polar classes. Panel a1 marks CED-9 as the query and BCL2 as a target in a database, with Material Symbols icons. The v14 PDF and PNG need Inkscape and are not yet exported. |
| [v15 panel a](Figure1a-v15.svg) | Panel a only. HP replaces the slashed form. Two arrowheads on the score trace show the direction of extension. The seed label says the flat trace already counts the 17 seed matches. A legend explains the tick and × between the HP rows. The seed and extension move from yellow to HP pink. New counts from the FASTA: BH1 5 of 20 identical and 18 of 20 same HP class; kept region 5 of 26 identical. Panel letter at 8 pt; the panel is 24 units taller. |
