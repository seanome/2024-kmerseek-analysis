# Figure 1. Hydrophobic–polar patterns persist at low sequence identity

**Working draft, v15.** [Editable SVG](Figure1-v15.svg) · [SVG for Illustrator, Arial and Courier New](Figure1-v15-illustrator.svg) · [PDF, Arial and Courier New](Figure1-v15.pdf) · [Results and transition](results.md) · [Legend](caption.md)

![Figure 1: a, the CED-9 and BCL2 seed and its extension; b, class agreement against pair identity in Pfam seed alignments](Figure1-v15-preview.png)

Figure 1 has two panels. Panels b, c and d of v14 (bits per letter, k-mer length for equal information, E-value calibration) are now Supplementary Fig. S1g–i in [PR 248](https://github.com/seanome/2024-kmerseek-analysis/pull/248), commit cadcbf6e, moved unchanged; their values are copied here as [suppfig1_ghi_values.csv](suppfig1_ghi_values.csv). The v14 code, legends and Sherlock plan remain at commit c14d78f6 of this branch. Other versions are open as Supplementary Fig. S3a–b ([PR 265](https://github.com/seanome/2024-kmerseek-analysis/pull/265), UniRef50) and Supplementary Fig. S4 with the Sherlock plan ([PR 263](https://github.com/seanome/2024-kmerseek-analysis/pull/263)). PR 263 also adds an older, v14 copy of this folder, which conflicts with this one: merge only its S4 files. The [source notes](results.md#source-and-scope-notes-for-the-authors) explain the Cys2 denominator.

## What the panels measure

- **a** uses [the original example](../../figures/fig1_values.json) and [the two protein sequences](https://github.com/seanome/kmerseek/blob/main/docs/examples/ced9_vs_bcl2_pair_example.html). The first ten residues show the H/P encoding. Step 2 applies kmerseek v0.6.0's rule (`find_matched_regions` and `xdrop_walk` in src/rust/search.rs): the three shared 17-mers at CED-9 163, 164 and 165 merge into one exact 19-residue seed, 163–181; each side then scores +1 per H/P match and −2 per mismatch, and stops once the score is more than 8 below its best (X-drop stops at 155 and 194). The kept region is CED-9 163–188 and BCL2 139–164, with score S = 20. Black outline boxes mark the 20 residues of each protein's BCL-2 homology 1 (BH1) motif. This is a calculation on a fixed pair; no search was run. [Per-position trace](extension.tsv)
- **b** draws κ and the same-class share against pair identity from the tables of commit 106cf24d (now on PR 248's branch), copied here: [by identity](sf1_pfam_class_agreement_by_identity.csv) and [CED-9 vs BCL2](sf1_ced9_bcl2_pfam_pair.csv) (sha256 3597ccb7… and 4484f168…). PR 248 has dropped its own κ-against-identity plot, so this is the only one. [Plotted values](Figure1-v15-values.tsv): every line in panel b, one row per alphabet and identity bin, plus the four stars; identity and agreement are fractions (0 to 1), not percent.
- **Results numbers from Supplementary Fig. S1g–i** (bits per letter, k-mer length, E-value calibration): [their values](suppfig1_ghi_values.csv), copied from PR 248 at commit cadcbf6e (sha256 4f39c47b…).

## Rebuild

From this directory, run these with Python 3. The check uses only the standard library.

```sh
python verify.py
shasum -a 256 -c history/SHA256SUMS
python figure.py
```

`verify.py` rebuilds the SVGs and tables in a temporary folder, checks they match the committed ones byte for byte, checks the panel a numbers against the sequences and the H/P letters against kmerseek's Lehninger classes, checks that the legend, Results and this README quote the numbers the tables give (each phrase as many times as expected), and checks that the PDF and preview were exported from the current SVG. `python figure.py` also exports the PDF and the preview PNG with Inkscape from the Illustrator copy, so both use Arial and Courier New; `--svg-only` skips that. The main SVG lists Liberation Sans and Mono first, which have the same letter widths, then Arial and Helvetica. `.gitattributes` keeps line endings as LF, so the byte comparisons also pass on Windows.

## Revision history

These are reconstructed design milestones. The original data products remain linked through the prior PRs. [Historical source snapshots](history/sources.zip) include the available prior scripts, input tables and prompts. Their older instructions are archival. The Sherlock plan for the moved panels is at commit c14d78f6 of this branch and in PR 263.

| Snapshot | Change |
| --- | --- |
| [Original](history/original.svg) | Supplied raster image embedded in SVG. Pfam conservation and seed reach occupy the lower panels. |
| [v1](history/v01.svg) | Editable reconstruction with alphabet entropy, equivalent lengths and run calibration. |
| [Calibration revision](history/v01-calibration.svg) | Separate matched v0.5 score comparison and v0.6 decoy check. |
| [v2](history/v02.svg) | Three overlapping windows show how three overlapping 17-mers give a 19-residue exact match. |
| [v3](history/v03.svg) | Start-position plot and shaded protein ribbon. |
| [v4](history/v04.svg) | Explicit coordinate subtraction and revised step labels. |
| [v5](history/v05.svg) | Paired windows and a database comparison table. |
| [v6 panel b](history/v06-panel-b.svg) | Horizontal bar layout preview. |
| [v7 analysis brief](history/v07-sherlock.md) | Literature and data-source review. No new full-figure export for v6 or v7. |
| [v8](history/v08.svg) | Three-step alignment layout. This intermediate proof had a label crossing the ribbon. |
| [v9](history/v09.svg) | Moved the label, added BFD and left unmeasured backgrounds blank. |
| [v10](history/v10.svg) | Vertical bars and uniform amino acid reference. |
| [v11](history/v11.svg) | Explicit mean information and entropy definition. |
| [v12](Figure1-v12.svg) | Ten-residue previews and an actual X-drop trace. The 19-residue exact match in earlier revisions and the 26-residue extended region answer different questions. |
| [v13](Figure1-v13.svg) | Panel a2 highlights both UniProt BH1 motifs and labels their shared 20 columns beneath the alignment. Panel a3 retains the full-protein maps. |
| [v14](Figure1-v14.svg) | One colour per meaning across all panels (Okabe-Ito): BH1 moves from a gold fill to a black outline box with no fill, the seed to yellow, the score trace to the H/P pink, panel d methods to greys so alphabet colours mean only alphabets. Panel b labels the hydrophobic and polar classes. Panel a1 marks CED-9 as the query and BCL2 as a target in a database, with Material Symbols icons. The v14 PDF and PNG need Inkscape and are not yet exported. |
| [v15](Figure1-v15.svg) | Figure 1 is now a and a new b (κ against pair identity); old b–d are Supplementary Fig. S1g–i in PR 248. Panel a follows kmerseek v0.6.0: a 19-residue seed from three shared 17-mers, stops when the score is more than 8 below its best (155 and 194), extension +7. Every key sits above the marks it explains, and the stop rule sits in step 2's key; ticks and crosses have a key; the BH1 motif is a box on the protein line in step 3. Cys2 is blue (#0072B2). Text is at most 7 pt at 183 mm wide, and the figure is under 170 mm tall. [PDF](Figure1-v15.pdf). |
