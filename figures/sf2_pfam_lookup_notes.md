# SF2 Pfam lookup: facts for the caption

Source: `tables/sf1_pfam_class_agreement_by_identity.csv`, written by
`scripts/sf1_pfam_class_agreement.py summarise` from the per-pair scores of
Sherlock job 56446214. The pairs are up to 6 random pairs per family from the
Pfam-A 38.2 seed alignments (`Pfam-A.seed.gz`, random seed 0), kept when they
have at least 50 aligned positions where both residues are standard.

Bin rule: each 10-point identity bin leaves out its lower edge and includes its
upper edge (polars `cut(..., left_closed=False)`). The first bin includes
identity 0. Identity is the pair's sequence identity over the alignment
(`seqid_ali`).

Means of observed share, chance share and kappa are over the pairs where kappa
is defined (chance share below 1). Only cys2 has pairs where it is not: pairs
where neither sequence has a cysteine at any aligned position.

| bin | pairs | cys2 pairs with kappa defined |
|---|---:|---:|
| identity ≤10% | 479 | 390 |
| identity >10% to 20% | 15,928 | 13,313 |
| identity >20% to 30% | 37,085 | 30,373 |
| identity >30% to 40% | 34,512 | 27,497 |
| identity >40% to 50% | 25,168 | 19,708 |
| identity >50% to 60% | 16,340 | 12,828 |
| identity >60% to 70% | 11,277 | 8,919 |
| identity >70% to 80% | 6,584 | 5,193 |
| identity >80% to 90% | 688 | 552 |
| identity >90% to 100% | 421 | 311 |
| all identities | 148,482 | 119,084 |

The all-identities row is in `tables/sf2_pfam_lookup.tsv` only; it is not drawn.
