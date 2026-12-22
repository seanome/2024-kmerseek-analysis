**Supplementary Fig. 2. [title: Olga]**

Panels a and b compare the 24 alphabets of Supplementary Fig. 1 on Pfam-A 38.2 seed-alignment pairs with at least 50 aligned positions: 148,482 pairs, in 10-point identity bins. Cohen's κ is the agreement in class between aligned residues beyond chance: 0 is the agreement expected by chance from each pair's class make-up, and 1 is every aligned position in the same class. Higher is better.

**a, Pairs in each identity bin.** Bars are numbers of pairs, and each step on the axis is ten times the one before. The bins at the ends are small: 479 pairs at 10% identity or less, 688 above 80% and at most 90%, and 421 above 90%.

**b, Gain over the 20 amino acids.** Lines are each alphabet's mean κ over the pairs in a bin minus that of protein20, the 20 amino acids, in the same bin (Δκ = κ_alphabet − κ_protein20), drawn at the middle of the bin. protein20 is therefore the black line at 0, and above 0 is better than the 20 amino acids. Purple is hp_thomas_dill2; the pink line is hp_lehninger2, the HP alphabet of Fig. 1; the purple band spans the 8 HP alphabets; grey lines are the 14 other reduced alphabets, with gbmr4 named; the dashed line with open squares is cys2, the control. All 8 HP alphabets are above protein20 in all 10 bins. hp_lehninger2 has the lowest mean κ of the 8 HP alphabets in 7 of the 10 bins, and hp_thomas_dill2 has the highest in 8 of the 10. The gain of the HP alphabets is largest at 20% to 30% identity and shrinks towards 0 at the highest identities, where most aligned residues are the same amino acid. Figure 1b plots mean κ itself against identity, from the same table.

Error bars, on hp_thomas_dill2 only, are 95% intervals from resampling the pairs 1,000 times, with the same pairs for both alphabets. Up to 6 pairs come from one Pfam family, so tables/sf1_pfam_class_agreement_by_identity.csv also gives intervals for mean κ from resampling whole families, 500 times: every HP alphabet's interval lies above protein20's in all ten bins.

cys2 uses the 119,084 of 148,482 pairs that have a cysteine at an aligned position. In 30,776 of these pairs only one sequence has a cysteine, so the observed share equals the chance share and κ is 0. Over the 88,308 pairs where both sequences have a cysteine, mean κ is 0.47 (0.30 in the bin above 20% and at most 30% identity, against 0.21 for all 30,373 pairs there).

Rebuild with scripts/sf1_pfam_class_agreement_figure_by_identity.py, then scripts/assemble_suppfig1_suppfig2.py.
