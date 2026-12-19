**b**, Bits carried by one letter of four kmerseek v0.6.0 alphabets, in five protein
databases. Top: the residue classes of each alphabet (H/P: hydrophobic residues gold,
polar residues blue). Bottom: one bar per database and alphabet, on one shared axis from 0
to log2(20) = 4.322 bits, the most a 20-letter code can carry; the number past each bar
is its value to three decimals. Bits per letter is H = −Σ p_j log2 p_j, where p_j is the
share of all standard residues in the database that fall in class j, pooled over every
sequence with no weighting. UniRef100, UniRef90 and UniRef50 are UniProt release 2026_04
(one representative sequence per cluster: 94.1, 46.8 and 12.7 billion standard
residues); Swiss-Prot (209,008,777 residues, the same counts as panel c) and the human
reference proteome UP000005640 (one canonical sequence per gene, 11,456,316 residues)
are release 2026_03. X, B, Z, U and O are left out of the frequencies. Human H/P is
0.99999 bits and prints as 1.000. Bits per letter is the entropy of one encoded letter,
not a search score or the chance that two letters match.
