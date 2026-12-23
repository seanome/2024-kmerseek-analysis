Legend of the former Figure 1b (until Figure 1 v15).

Bits carried by one letter of four kmerseek v0.6.0 alphabets, in five protein
databases. Top: the residue classes of each alphabet (HP: hydrophobic residues gold,
polar residues blue). Bottom: one panel per alphabet and one row per database; each dot
is that database's value (Swiss-Prot filled, the other databases open), and the number
at the right of each row is the value to three decimals. Each panel has its own x scale,
zoomed to its five values, so dots are compared within a panel, not across panels. Under
each panel, spread = (highest − lowest) ÷ the Swiss-Prot value. Bits per letter is
H = −Σ p_j log2 p_j, where p_j is the share of all standard residues in the database that
fall in class j, pooled over every sequence with no weighting. UniRef100, UniRef90 and
UniRef50 are UniProt release 2026_04 (one representative sequence per cluster: 94.1, 46.8
and 12.7 billion standard residues); Swiss-Prot (209,008,777 residues, the same counts as
notebook 363) and the human reference proteome UP000005640 (one canonical sequence per gene,
11,456,316 residues) are release 2026_03. X, B, Z, U and O are left out of the
frequencies. Human HP is 0.99999 bits and prints as 1.000. Bits per letter is the
entropy of one encoded letter, not a search score or the chance that two letters match.

Design note, not part of the caption: per-panel scales with dots replace the v7 spec's
shared 0 to 4.322 bit axis with bars from zero, at Olga's request in the PR 257 review
(2026-12-19).
