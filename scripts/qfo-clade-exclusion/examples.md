# What broadening an exclusion removes

Each row includes everything removed above it. The examples below use the taxonomy
recorded in the local Swiss-Prot file dated 2025-07-03, containing 572,970 entries.
Counts were recomputed on 2026-12-17; they are not claims about the current release.

![Additional Swiss-Prot proteins removed](figures/swissprot_exclusions.png)

| Level | Mouse | Fruit fly | E. coli |
|---|---|---|---|
| Species | Mus musculus | Drosophila melanogaster | Escherichia coli, including strains |
| Genus | Mus: adds M. spretus, M. caroli and other mice | Drosophila: adds D. simulans, D. yakuba and others | Escherichia: adds E. fergusonii and E. albertii |
| Family | Muridae: adds rats and gerbils | Drosophilidae: adds Scaptomyza and Zaprionus | Enterobacteriaceae: adds Salmonella and Shigella |
| Order | Rodentia: adds hamsters, guinea pigs and squirrels | Diptera: adds mosquitoes and houseflies | Enterobacterales: adds Yersinia and Pectobacterium |
| Class | Mammalia: adds humans, cows and rabbits | Insecta: adds moths, bees and grasshoppers | Gammaproteobacteria: adds Pseudomonas, Vibrio and Haemophilus |

## Additional proteins at each step

| Exclusion | Mouse | Fruit fly | E. coli |
|---|---:|---:|---:|
| Species | 17,235 | 3,816 | 23,267 |
| Add rest of genus | 53 | 2,321 | 703 |
| Add rest of family | 8,343 | 13 | 23,548 |
| Add rest of order | 1,568 | 1,215 | 15,859 |
| Add rest of class | 40,694 | 2,636 | 60,132 |
| Total at class exclusion | 67,893 | 10,001 | 123,509 |

The mouse genus step adds 12 named species but only 53 proteins: M. spretus (13),
M. caroli (10), M. pahari (8), M. spicilegus (7), M. saxicola (5), M. terricolor (3),
M. cookii (2), and one each from M. cervicolor, M. macedonicus, M. poschiavinus,
M. platythrix and M. minutoides. Their scientific names were checked as species-rank
entries in the local NCBI taxonomy snapshot dated 2026-09-13.

The two-species example is E. coli: E. fergusonii contributes 700 proteins and
E. albertii contributes three. Multiple strain records are combined within those
species. The full organism-label counts are in `design/swissprot_examples.json.gz`.

The previous mouse increment of 51 counted two Mus musculus polyomavirus proteins
as mouse proteins. The previous fly increment of 2,315 similarly counted six
Drosophila melanogaster sigma-virus proteins as fly proteins. The recount requires
the species-name match to agree with genus membership in the OC lineage. A regression
test covers this case. The original class totals are unaffected.

A genus can contain several species but add very few reviewed proteins. Rank alone
therefore does not tell us how much reference evidence an exclusion removes.

Rebuild the counts with `count_examples.py`, then the figure with `plot_examples.py`.
Both accept explicit input and output paths; the figure also takes the repository root
so it uses the committed publication style. The exported PDF contains embedded Arial.
