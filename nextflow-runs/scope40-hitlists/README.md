# SCOPe40 hit lists

Every tool of the leaderboard's Table 1 searched all against all on ASTRAL SCOPe 2.08 at 40%
identity (15,177 domains), with each search's whole hit list kept, then scored per query by
`bin/score_hitlist.py`. The scorer follows Foldseek's benchmark script
(`bench.noselfhit.awk`, github.com/steineggerlab/foldseek-analysis) with LoL-align's
denominators (soedinglab/LoLalign-analysis, the same script except lines 26-27: the
superfamily and fold counts leave the query out). `sensitivity` is on LoL-align's scale and
`sensitivity_foldseek_script` on Foldseek's original one; `make test` checks both against the
two scripts on made-up hit lists. The leaderboard's SCOPe40 page reads the scored rows.

What runs where:

| step | tools | input |
|---|---|---|
| `make score-kmerseek` | kmerseek, 16 settings, real and shuffled queries | the pair tables the scope40-alphabet-ksize-v040 combination runs kept on Sherlock (no search) |
| `make run-sbatch` | Foldseek | the domain structures, `pdbstyle-2.08` (experimental, from the PDB) |
| | ProstT5 + Foldseek, MMseqs2 (one round and three), phmmer, jackhmmer (3 rounds), HH-suite (hhsearch, single-sequence profiles) | the domain sequences, and the same queries shuffled with their dipeptide counts kept (k = 2, seed 1) |
| | TEA, sensitive and exact (Pantolini et al. 2026, Methods 6.5): `tea_convert` rewrites each sequence in TEA's 20 letters with ESM-2 on a GPU, then MMseqs2 18.8cc5c searches with TEA's matrix, `--comp-bias-corr 0 --mask 0 --gap-open 18 --gap-extend 3` | the same two sequence sets |
| | Foldseek-TM: Foldseek's prefilter, then its TM-align mode (`--alignment-type 1 -a`), hits ranked by the TM-score normalised by query length | the domain structures |
| | 3Di, sensitive and exact (the TEA paper's 3Di rows): Foldseek writes each structure as 3Di text, then MMseqs2 18.8cc5c searches it with Foldseek's `mat3di.out`, `--comp-bias-corr 0 --mask 0 --gap-open 12 --gap-extend 1` | the domain structures |

TEA has no published container, and Sherlock's glibc (2.17) is too old for one of its requirements, so `make tea-env` once installs it inside the official PyTorch image, into a virtual environment under `$SCRATCH/venvs/tea` that works only inside that image.
The search command was run on a laptop with MMseqs2 18.8cc5c and is accepted. The 2026-12-04
run on Sherlock gave TEA rows for the real and the shuffled queries, 5,737 queries each. They
are in `tables/scope40_hitlists_run_2026-12-04_mean_sensitivity.tsv`, which holds the mean of
`sensitivity_foldseek_script`.

`tea_sensitive.default.real` next to the paper's own file,
`data/tea_scope40_rocx_files/tea_all.rocx` (5,737 queries, Foldseek's denominators), means
only; the queries have not been compared one by one:

| level | this run | paper's file |
|---|---|---|
| family | 0.819 | 0.802 |
| superfamily | 0.591 | 0.580 |
| fold | 0.092 | 0.087 |

MMseqs2 searches with `-e 10000` (`params.mmseqs_evalue`); every other tool uses `-e 10`.
The benchmark's own script has `-e 10000`
(steineggerlab/foldseek-analysis, `scopbenchmark/scripts/runMMseqs.sh`). With `-e 10` the
2026-12-04 run scored MMseqs2 at family 0.328, against 0.403 in the paper's `mmseqs.rocx`.
The two means are over different query sets: 5,737 queries in this run and 5,713 in
`mmseqs.rocx`. All 5,713 are among the 5,737 of `tea_all.rocx`; 24 are missing. For 38 of the
shared queries the two paper files give different family sizes (`FAMCNT`), so the paper's
MMseqs2 search may have used a different set of domains. The 2026-12-08 run with `-e 10000` scored 0.328 / 0.130 / 0.000 again (`tables/scope40_hitlists_run_2026-12-08_mean_sensitivity.tsv`), so the E-value cutoff is not the cause. Of the 5,713 queries in the paper's file, 2,358 score higher there, 3,040 the same and 315 higher here; on those 5,713 queries alone this run scores family 0.326. Example: from `d2f23a1` the paper's file finds its one family member; here `d1grja1` is not among the top hits.

The cause is MMseqs2's prefilter, the fast first pass that picks which pairs get aligned (tested 2026-12-08, `tables/scope40_mmseqs2_gap_tests_2026-12-08.tsv`). At `-s 7.5` it passes about 236 targets per query. With the prefilter off (`--prefilter-mode 2`, every pair aligned) the same MMseqs2 scores 0.411 / 0.171 / 0.001, against 0.403 / 0.172 / 0.001 in the paper's file, and the `d2f23a1`-`d1grja1` pair is found at 22 bits. MMseqs2 13.45111 with the benchmark script's exact command scores 0.328 / 0.129 / 0.001, so the version is not the cause. How the paper's file was made is not known; the pipeline still runs the `-s 7.5` search.

The Foldseek database is built from the first NMR model of each file. With every model it
held 39,611 entries for 15,177 files. One file, `d6a1ia1.ent`, has no coordinates, so the
structure tools search 15,176 domains.

Foldseek's TM mode, the 3Di text export and both 3Di searches were run on Sherlock on 40
structures (2026-12-04) with the same images. The 2026-12-04 run has full-size rows for
Foldseek and Foldseek-TM in the same table, but its database held every NMR model (39,611
entries), so those rows are marked and the rerun with the first model only is pending. The
table has no 3Di rows. Foldseek names the 48 domains that span two chains `d1w2w.1_A` and `d1w2w.1_B`;
every Foldseek step keeps the first 7 characters, which is the domain id.

The sequence file names those 48 domains with a leading g (`g1w2w.1`), the structure files
with a d (`d1w2w.1.ent`). Until 2026-12-08 the Foldseek steps kept the d, so the scorer
counted every hit to those domains as a false positive and gave the 48 as queries no hits.
The steps now write the g name. The 2026-12-06 run (first NMR model only, 15,176 domains)
was made before that fix; its hit lists were rescored on a laptop with the names corrected.
Both sets of means are in `tables/scope40_hitlists_run_2026-12-06_mean_sensitivity.tsv`.
The `scored/` files on Sherlock still hold the uncorrected scores until the steps are rerun.

Mean of `sensitivity_foldseek_script` over 5,737 queries, names corrected, next to the
papers' own files (5,713 queries; means only, the queries were not compared one by one):

| tool | family | superfamily | fold | paper's file |
|---|---|---|---|---|
| Foldseek | 0.816 | 0.570 | 0.099 | 0.817 / 0.574 / 0.102 |
| Foldseek-TM | 0.757 | 0.520 | 0.082 | none |
| 3Di sensitive | 0.666 | 0.425 | 0.057 | 0.646 / 0.407 / 0.051 |
| 3Di exact | 0.386 | 0.192 | 0.014 | 0.382 / 0.189 / 0.014 |

Not here yet, from the Foldseek paper's Fig. 2: TM-align, Dali and CE (days of cluster time
each), Geometricus, CLE-SW and 3D-BLAST. From the TEA paper: EBA and the exhaustive TEA + 3Di
alignment.

Not here: hmmscan (it scores a sequence against Pfam models, not one domain against another)
and the Kyte-Doolittle composition scan of notebook 231 (its ranking of targets is not defined
yet).

## Launch (Sherlock)

```bash
cd $SCRATCH/2024-kmerseek-scope40-hitlists/nextflow-runs/scope40-hitlists
make pdbstyle          # once, on the login node: 15,177 structures into $SCRATCH/scope/pdbstyle-2.08
make tea-env           # once: tea_convert, installed inside the PyTorch image
make score-kmerseek    # 32 short array tasks, no search
make run-sbatch        # the searches; make watch to see the task table
```

Outputs: `$SCRATCH/scope/results-scope40-hitlists/{hits,scored,kmerseek}`. Each search gives
`<tool>.<setting>.<real|shuffled_k2_seed1>.hits.tsv.gz` (query, target, bit score, E-value) and
`scored/*.per_query.parquet` plus `*.hits_to_first_fp.parquet`.

## False positives per query, and the E-value check

A hit to a domain of a different fold is a false positive. Counting them at a score cut-off and
dividing by the 5,713 queries gives an E-value measured on the benchmark, in the same unit for
every tool and every kmerseek alphabet.

```bash
cd $SCRATCH/2024-kmerseek-scope40-fp-per-query/nextflow-runs/scope40-hitlists
make test                     # two hand-worked cases, no Sherlock needed
make fp-per-query-sbatch      # 92 array tasks listed in curves/tasks_fp_per_query.tsv, no search
make merge-measured-sbatch    # the eight kmerseek searches of the Results draft as one list
```

Outputs, under `$SCRATCH/scope/results-scope40-hitlists/`:

- `fp_per_query/<list>.fp_per_query.tsv`: the share of each query's family, superfamily and
  fold relatives found (mean of the 5,713 queries) against different-fold hits per query.
- `fp_per_query/<list>.evalue_check.tsv` (kmerseek only): for each reported E-value from
  1e-12 to 1e4, the different-fold hits per query measured at that cut-off.
- `merged_measured/merge_summary.tsv`: sensitivity up to the first false positive for each of
  the eight searches, for their merge by smallest reported E-value, and for their merge by
  smallest measured count. The measured count of a hit is read from the other half of a
  random split of the domains, so no query is scored with a count it helped to make.

`scripts/scope40_fp_per_query.py --collect --fp <fp_per_query> --merged <merged_measured>`
turns local copies of those into `tables/scope40_fp_per_query_*.tsv`,
`tables/scope40_evalue_check.tsv`, `tables/scope40_merge_measured_summary.tsv` and the four
`figures/scope40_*_kmerseek_v050` figures.

Measured asks (2026-12-08): the array, 92 tasks, peak 21.5 GB (ask 48 GB, 30 min); the merge,
45.2 GB and 20 min 30 s (ask 64 GB, 1 h).

## First asks, from measured runs

The closest measured task is one search of the QfO midi-plus run on Sherlock (trace
`run-midi-plus-all-qfo/qfo_pfam_region.2026-09-*.trace.txt`): 998 human proteins (570,697
residues) against the zebrafish proteome (25,698 proteins, 13,829,992 residues), 7.89e12
residue pairs. SCOPe40 against itself is 2,805,012 x 2,805,012 = 7.87e12 residue pairs, the
same. It has 15.2 times the queries, so a tool whose cost grows per query against the whole
database (hhsearch, jackhmmer) can take up to 15.2 x (2.8 / 13.8) = 3.1 times as long. The
prediction column is that range; the ask adds room above the top of it.

| task | measured analog (zebrafish task) | predicted for SCOPe40 | first ask |
|---|---|---|---|
| foldseekStructureDb | foldseekDb, 2 builds: 0.27 core-hours together, peak 0.7 GB | minutes | 8 cores, 8 GB, 2 h |
| foldseekSearch | 35 s on 16 cores, peak 1.5 GB | 1 to 2 min | 16 cores, 8 GB, 2 h |
| prostt5Db (x2: real, shuffled) | 3 builds: 5.3 core-hours and 0.66 GPU-hours together, peak 2.9 GB | about 0.2 GPU-hours each | 8 cores, 1 GPU, 32 GB, 2 h |
| prostt5Search (x2) | 25 s on 16 cores, peak 1.5 GB | 1 to 2 min | 16 cores, 8 GB, 2 h |
| mmseqsSearch, one round (x2) | 6 s on 16 cores, peak 1.1 GB | under 1 min | 16 cores, 8 GB, 2 h |
| mmseqsSearch, three rounds (x2) | 22 s on 16 cores, peak 1.1 GB | about 1 min | 16 cores, 8 GB, 2 h |
| hmmerSearch phmmer (x2) | 5 min 21 s on 8 cores, peak 4.9 GB | 5 to 17 min | 8 cores, 8 GB, 2 h |
| hmmerSearch jackhmmer -N 3 (x2) | 24 min 32 s on 8 cores, peak 5.2 GB | 25 to 76 min | 8 cores, 8 GB, 6 h |
| hhDb (x2) | hhblitsBuildDB, 7 builds: 30.9 core-hours at 8 cores, about 33 min each, peak 1.8 GB | about 10 min | 8 cores, 8 GB, 2 h |
| hhSearch (x2) | 1 h 49 min on 16 cores, peak 23.4 GB | 1.8 to 5.6 h | 16 cores, 48 GB, 12 h |
| teaConvert (x2: real, shuffled) | not measured (new); ESM-2 650M over 2.8 M residues, about the size of prostt5Db's job | under 0.5 GPU-hours each | 4 cores, 1 GPU, 32 GB, 2 h |
| matrixSearch, TEA (x4) | the sensitive command on 8 laptop cores: 8 min 34 s for 30.3 M hits (on a failed conversion, so real text may differ) | 5 to 20 min | 16 cores, 16 GB, 4 h |
| foldseekTmSearch | not measured (new); the Foldseek paper's figure puts Foldseek-TM near 2,000 s for 11,211 domains | 1 to 3 h | 32 cores, 32 GB, 12 h |
| threeDiFasta | not measured (new); reads the database foldseekStructureDb built | under 5 min | 2 cores, 4 GB, 30 min |
| matrixSearch, 3Di (x2) | not measured at full size; 40 structures ran in seconds | 5 to 20 min | 16 cores, 16 GB, 4 h |
| scoreHits (x20) | not measured (new); largest hit list about 15,177 x 2,000 = 30 M rows | under 10 min | 2 cores, 16 GB, 1 h |
| score_existing_kmerseek (x32) | not measured (new); largest table 8.6 GB of parquet (dayhoff6 k6) | under 30 min | 4 cores, 128 GB, 2 h |

First usable result: the kmerseek rows, within about an hour of `make score-kmerseek`. The
whole search run is set by hhsearch, about 2 to 6 hours once its databases are built; every
other tool finishes inside the first hour. To get results sooner, run without HH-suite first:
`make run-sbatch NF_ARGS="--tools foldseek,prostt5,mmseqs2_seqseq,mmseqs2_iterative,hmmer3_phmmer,hmmer3_jackhmmer"`,
then the same with `--tools hhblits`.

## Pilot: the run E-value with its constants fitted inside kmerseek (kmerseek PR 173)

kmerseek PR 173 fits the run E-value's two constants, K_run and r_run, on the index when it
is built, and reports `region_run_fitted_evalue`. `pilot_run_fitted/` builds that binary on
Sherlock, rebuilds three SCOPe40 indexes, reruns the 0.5.0 searches on them, and counts
different-fold hits per query at each cut-off of both run E-values.

```bash
sbatch --chdir=$SCRATCH/kmerseek-run-evalue-fit pilot_run_fitted/build_kmerseek.sbatch
mkdir -p logs && sbatch --mem=<memory> --time=<time> --export=ALL,LINE=<n>,HERE=$PWD/pilot_run_fitted,BIN=<kmerseek> pilot_run_fitted/search.sbatch
```

Decision rule, set before the run: all three searches give 0.5 to 2 different-fold hits per
query at a fitted run E-value of 1. Result: not met. One of three is inside the range, and
it was inside before the fit.

| search | K_run | r_run | run E-value of 1 | fitted run E-value of 1 | average a whole-number score allows |
|---|---|---|---|---|---|
| hp_thomas_dill2 k=16, C=2 | 0.257 | 0.964 | 0.587 | 0.576 | 0.73 |
| hsdm17 k=4, c_max | 0.394 | 0.962 | 0.138 | 0.150 | 0.39 |
| protein20 k=4, c_max | 0.475 | 0.952 | 0.116 | 0.092 | 0.33 |

The last column: a run length is a whole number, and one more agreeing position multiplies
the run E-value by Pr(same). The runs that pass a cut-off c have E-values from
c x Pr(same) to c, so even a calibrated run E-value gives fewer than c hits per query:
c x (1 - Pr(same)) / ln(1 / Pr(same)) on average. Pr(same) is 0.51, 0.10 and 0.06 for the
three alphabets.

What was ruled out: the search filters. With `--min-shared-kmers 1 --max-query-pvalue 1
--min-region-score 0` (jobs with `OPEN=1`) hp_thomas_dill2 and protein20 give the same
counts at every cut-off up to 10 (3,288 and 523 at a fitted E-value of 1, both ways).

What is not explained: at a cut-off of 1, hsdm17 and protein20 sit 2.8 and 2.9 times below
the whole-number average without the fit, and 2.6 and 3.6 times below it with the fit.

The hsdm17 search returned the same 113,801,909 pairs and 603,160,564 rows as the 0.5.0
run. Peak memory was 26.8 GB for hsdm17 (110 GB asked), 10.7 GB for hp_thomas_dill2 and
6.5 GB for protein20; tables in `tables/scope40_run_fitted_pilot.tsv`, figure
`figures/scope40_run_fitted_pilot_kmerseek_pr173.png`
(`scripts/scope40_run_fitted_pilot_figure.py`).
The script reads the `*.evalue_check.tsv` files that `search.sbatch` writes on Sherlock, in
`$SCRATCH/scope/results-scope40-hitlists/run_fitted_pilot/evalue_check`; copy that folder
and pass it as `--collect DIR`.

### Why the pilot's counts are low: controls with shuffled queries

`pilot_run_fitted/controls.sbatch` searches the 15,177 SCOPe40 domains, each shuffled
keeping its dipeptide counts, against the real domains, so every hit is chance. Counts are
in `tables/scope40_run_fitted_controls/`, the summary in
`tables/scope40_run_fitted_controls.tsv`, and
`scripts/scope40_run_fitted_controls_figure.py` draws the figure. Run for protein20 k=4 and
hp_thomas_dill2 k=16. The hsdm17 k=4 control (Sherlock job 55423246) finished later, with
Pr(same) from the whole proteins only: 0.26 chance hits per query at a run E-value of 1
(3,946 pairs), where whole-number run lengths and domain ends give about 0.36. It is not in
the figure.

![Chance hits per query divided by the cut-off, shuffled queries](../../figures/scope40_run_fitted_controls_kmerseek_pr173.png)

Chance hits per query at a run E-value (formula, no fit) of 1:

| search | default | Pr(same) from the whole proteins | expected |
|---|---|---|---|
| protein20 k=4 | 0.092 | 0.31 | 0.31 |
| hp_thomas_dill2 k=16 | 0.49 | 0.43 | 0.52 |

Runs occur about as often as chance predicts: protein20 has 21,096 runs of 7 or more
positions where independent positions give 23,780, and hp_thomas_dill2 has 4.20 million
runs of 20 or more where they give 4.61 million. Three things in how the E-value is
assigned to a run lower the count of hits below the cut-off:

1. A run length is a whole number (already in the pilot section): a factor of 0.34 for
   protein20 and 0.73 for hp_thomas_dill2.
2. By default kmerseek counts Pr(same), the chance that two positions match, from the
   run's own matching residues (`--pr-same-from region`). A run of 7 residues cannot show
   20 amino acids, so its Pr(same) averages 0.070 where the two whole proteins give 0.062,
   and (0.070 / 0.062)^7 = 2.3 times larger E-values. Counting Pr(same) from the whole
   proteins raises protein20 from 0.092 to 0.31. The 2.3 is for a run of exactly 7
   positions; the measured rise is larger, a factor of 3.4 (0.3095 / 0.0916 in the summary
   table). With two classes a run of 29 positions
   shows both, and the default changes Pr(same) little (0.512 against 0.511). But the
   hp_thomas_dill2 count falls with the whole proteins, from 0.49 to 0.43 (7,463 to 6,550
   pairs), away from the expected 0.52. This is not explained yet.
3. The formula counts every pair of positions as a possible start of a run, but a run of L
   positions cannot start in the last L - 1 positions of a domain. SCOPe40 domains average
   185 residues: 93% of start pairs leave room for 7 positions and 71% for the 29 positions
   that an E-value of 1 needs under hp_thomas_dill2.

The expected column is 1 times 3. Ruled out: the benchmark's fold labels (shuffled queries
also give a low count, 0.075 for the fitted value where the pilot's real queries gave
0.092), extension (1,133 pairs
at a fitted E-value of 1 with it and 1,139 without), counting pairs or regions (equal to
within 3 at a cut-off of 1; at 100 the run value has 437 more regions than pairs for
protein20 and 2,544 more for hp_thomas_dill2), and the search filters (pilot section). Fitting on shuffled sequences in place
of database sequences raises protein20's fitted count from 0.075 to 0.124, so the fit made
on database sequences also sets K_run too high, but that is the smaller part.

What this means for kmerseek PR 173: fitting two constants cannot repair this, because the
shortfall depends on the length of the run and of each protein, not on the database alone.
Not tested: hsdm17, and whether a fit made with Pr(same) from the whole proteins meets the
rule (the stored fits were made with the default).

### The repair on trial: the run's Pr(same) times the two proteins' overlap

kmerseek PR 173 gained `--pr-same-from region-scaled` (commit 543ecb4). Pr(same) is still
counted from the run's own matching residues. The default formula assumes the query and
the target have the same amino-acid composition, which sets Pr(same) above the whole
proteins' value even for an ordinary run. The new setting multiplies the run's value by
the overlap of the two proteins' compositions, (sum over classes of sqrt(p_class x
q_class))^2, so an ordinary run gets the whole proteins' value and a low-complexity run
still gets a higher one. `controls.sbatch` with `PR_SAME=region-scaled` builds a new index
with this setting (so the fit uses it too) and searches with it. It also counts each
E-value at mid-p: moved halfway toward the E-value of a run one position longer. For the
formula that is kmerseek's `region_run_evalue_midp`; for the fitted value the script
multiplies by (1 + Pr(same)^r_run) / 2.

![Different-fold hits per query at an E-value of 1, default and repaired Pr(same)](../../figures/scope40_run_fitted_repair_kmerseek_pr173.png)

Different-fold hits per query at an E-value cut-off of 1, real SCOPe40 queries (5,713
queries; the rule is 0.5 to 2). Table: `tables/scope40_run_fitted_repair.tsv`, drawn by
`scripts/scope40_run_fitted_repair_figure.py`.

| search | Pr(same) | formula | formula, mid-p | fitted | fitted, mid-p |
|---|---|---|---|---|---|
| protein20 k=4 | default | 0.12 | not counted | 0.09 | not counted |
| protein20 k=4 | repaired | 0.36 | 0.74 | 0.19 | 0.46 |
| hp_thomas_dill2 k=16 | default | 0.59 | not counted | 0.58 | not counted |
| hp_thomas_dill2 k=16 | repaired | 0.63 | 0.83 | 0.58 | 0.77 |
| protein20 k=4 | database composition | 0.44 | 0.89 | 0.10 | 0.27 |
| hp_thomas_dill2 k=16 | database composition | 0.59 | 0.78 | 0.57 | 0.76 |

"repaired" is `region-scaled`. "database composition" is `--pr-same-from region-database`
(kmerseek commit a9fd2d7): the run's own matching residues are counted as before, with the
database's class composition as the background in place of the two proteins'. An ordinary
run then gets the database's Pr(same), the same for every pair. `PR_SAME=region-database`
builds its own index, which stores the composition and is fitted with this setting.

Chance hits per query at a cut-off of 1 with shuffled queries (15,177 queries, every hit
is chance), repaired Pr(same):

| search | formula | formula, mid-p | fitted | fitted, mid-p |
|---|---|---|---|---|
| protein20 k=4 | 0.27 | 0.61 | 0.15 | 0.35 |
| hp_thomas_dill2 k=16 | 0.53 | 0.71 | 0.49 | 0.65 |

The same with the database composition:

| search | formula | formula, mid-p | fitted | fitted, mid-p |
|---|---|---|---|---|
| protein20 k=4 | 0.31 | 0.75 | 0.09 | 0.20 |
| hp_thomas_dill2 k=16 | 0.50 | 0.66 | 0.47 | 0.63 |

The spread behind those averages, for the formula at mid-p: how many of the 5,713 queries
have 0, 1, 2, ... different-fold hits at an E-value of 1 or below
(`bin/scope40_wrong_hits_per_query.py`, table `tables/scope40_wrong_hits_per_query.tsv`,
figure by `scripts/scope40_wrong_hits_per_query_figure.py`). Its totals equal the counts
above (4,232, 5,077, 4,728 and 4,466 pairs).

![Queries by their number of different-fold hits at a mid-p run E-value of 1](../../figures/scope40_wrong_hits_per_query_kmerseek_pr173.png)

| different-fold hits of one query | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| an E-value of 1 that keeps its promise | 2,102 | 2,102 | 1,051 | 350 | 88 | 18 | 3 | 0 | 0 |
| protein20 k=4, proteins' overlap | 2,841 | 1,863 | 738 | 207 | 49 | 14 | 1 | 0 | 0 |
| protein20 k=4, database composition | 2,724 | 1,704 | 753 | 352 | 117 | 40 | 19 | 3 | 1 |
| hp_thomas_dill2 k=16, proteins' overlap | 2,563 | 1,983 | 855 | 236 | 60 | 10 | 5 | 1 | 0 |
| hp_thomas_dill2 k=16, database composition | 2,682 | 1,962 | 786 | 219 | 50 | 10 | 3 | 1 | 0 |

No query has more than 8, so the averages are not carried by a few queries. With the
database composition protein20 has more queries with 5 or more different-fold hits than
chance gives (63 against 21); with the proteins' overlap it has fewer (15).

**These bullets are from before the 2026-12-11 rerun.** Every search was then rerun with the
corrected r_run, and hsdm17 k=4 finished. For the current numbers, go to
[Reruns with the corrected r_run and the full database composition](#reruns-with-the-corrected-r_run-and-the-full-database-composition-2026-12-11).

Reading, with hsdm17 k=4 still running (Sherlock jobs 55528287 and 55528288):

- The formula with the repaired Pr(same), read at mid-p, meets the rule in both finished
  searches: 0.74 and 0.83 on real queries, 0.61 and 0.71 on shuffled queries.
- The fitted value does not meet it for protein20 (0.19, and 0.46 at mid-p). The fit
  lowers the count below the formula's in both searches. Fits made with the repaired
  Pr(same) on 500 database sequences: protein20 r_run 0.932, K_run 0.3936;
  hp_thomas_dill2 r_run 0.969, K_run 0.3055. Database sequences include real relatives of
  each other, and the controls section already found that fitting on them sets the fitted
  E-value too high.
- The database composition does the same job as the overlap repair. The formula at mid-p
  meets the rule in both searches with either: 0.89 and 0.78 with the database
  composition, 0.74 and 0.83 with the overlap.
- With the database composition the fit is worse for protein20: r_run 0.829, K_run 0.0804,
  rms 0.237 (hp_thomas_dill2: r_run 0.955, K_run 0.2242, rms 0.112), and the fitted count
  falls to 0.10.
- Correction, 2026-12-11: every "fitted, mid-p" number above was computed with r_run = 1
  in the factor (1 + Pr(same)^r_run) / 2, not the fitted r_run. `controls.sbatch` read
  r_run from the index log with a pattern that matched the line "Fitting r_run and K_run"
  first and got no number. With the fitted r_run the factor differs by at most 4% (protein20
  with the database composition: Pr(same)^0.829 = 0.100 against 0.062, so 0.550 against
  0.531); the other fits change it by about 1%. The pattern is fixed and
  every search was rerun (next section). The formula, mid-p and fitted columns do not use it.
- Fit made on shuffled sequences (`KA_NULL=shuffled-dipeptide`) with the proteins' overlap,
  read with the corrected r_run: protein20 r_run 1.005, K_run 1.0264, rms 0.001;
  hp_thomas_dill2 r_run 1.004, K_run 0.4451, rms 0.054. The formula's own constants are
  r_run 1 and K_run 1 - Pr(same): 0.94 and 0.49. Different-fold hits per query at 1:

  | search | formula | formula, mid-p | fitted | fitted, mid-p |
  |---|---|---|---|---|
  | protein20 k=4 | 0.36 | 0.74 | 0.38 | 0.76 |
  | hp_thomas_dill2 k=16 | 0.63 | 0.83 | 0.76 | 1.03 |

  On shuffled sequences the fit returns the formula for protein20 (0.38 against 0.36) and
  a count 1.2 times higher for hp_thomas_dill2. Shuffled queries, same order: protein20
  0.27, 0.61, 0.28, 0.63; hp_thomas_dill2 0.53, 0.71, 0.65, 0.87.

#### Reruns with the corrected r_run and the full database composition (2026-12-11)

Every search above was rerun with kmerseek bb66e4f (database composition counted on every
target, not a sample of 10,000) and the corrected r_run. One number is: per region an
E-value, per query-target pair the smallest one, pairs at or under 1 counted, divided by
5,713 queries. Files: `tables/scope40_run_fitted_controls/`, summary
`tables/scope40_run_fitted_repair.tsv`, figure
`figures/scope40_run_fitted_repair_kmerseek_pr173.png`.

Different-fold hits per query at an E-value of 1, fit made on database proteins:

| search | Pr(same) from | formula | formula, mid-p | fitted | fitted, mid-p |
|---|---|---|---|---|---|
| protein20 k=4 | overlap | 0.36 | 0.74 | 0.19 | 0.45 |
| protein20 k=4 | database composition | 0.45 | 0.90 | 0.11 | 0.26 |
| hsdm17 k=4 | overlap | 0.31 | 0.54 | 0.22 | 0.39 |
| hsdm17 k=4 | database composition | 0.46 | 0.68 | 0.30 | 0.46 |
| hp_thomas_dill2 k=16 | overlap | 0.63 | 0.83 | 0.58 | 0.76 |
| hp_thomas_dill2 k=16 | database composition | 0.59 | 0.78 | 0.57 | 0.75 |

Fit made on shuffled sequences (`KA_NULL=shuffled-dipeptide`):

| search | Pr(same) from | formula | formula, mid-p | fitted | fitted, mid-p |
|---|---|---|---|---|---|
| protein20 k=4 | overlap | 0.36 | 0.74 | 0.38 | 0.76 |
| protein20 k=4 | database composition | 0.45 | 0.90 | 0.46 | 0.90 |
| hsdm17 k=4 | overlap | 0.31 | 0.54 | 0.40 | 0.70 |
| hsdm17 k=4 | database composition | 0.46 | 0.68 | 0.48 | 0.74 |
| hp_thomas_dill2 k=16 | overlap | 0.63 | 0.83 | 0.76 | 1.03 |
| hp_thomas_dill2 k=16 | database composition | 0.59 | 0.78 | 1.18 | 1.56 |

- The formula at mid-p meets the rule (0.5 to 2) on real queries in all three searches
  with either setting. hsdm17 with the overlap is at 0.54. On shuffled
  queries hsdm17 is lower: 0.43 with the overlap, under the rule, and 0.55 with the
  database composition (table below). With the fit on database proteins no other
  column does.
- The fit made on database proteins lowers the count in every search and fails the rule
  for protein20 and hsdm17. The fit made on shuffled sequences passes at mid-p in all six
  rows, and returns the formula's count for protein20.
- The formula columns are not fully separate from the fit in these searches. They extend
  matches and join nearby ones, joining is decided with the index's Karlin-Altschul fit,
  and Pr(same) is counted over the joined stretch. Example, query d1lzka_ against d6ieya1,
  protein20 k=4: with the fit on database proteins, query residues 254-279
  (`TMELDPLRDEGIEYALRLLQAGVSV`) and 300-304 (`ERGA`) are joined into one region 254-304,
  Pr(same) 0.06048, run E-value 0.151; with the fit on shuffled sequences they stay two
  regions, Pr(same) 0.06098, run E-value 0.161. The longest run is 8 in both. This moved
  one pair across the cut-off of 1 (5,123 against 5,124 pairs). Each index gives identical
  output when searched twice (Sherlock job 55558432).
- The shuffled-query hsdm17 searches finished on 2026-12-11 (Sherlock jobs 55544149,
  55544162 and 55544172 completed; the fourth search, the overlap with the fit on shuffled
  sequences, wrote its counts but not its spread over queries). Chance hits per query at an E-value of 1,
  15,177 shuffled queries, where every hit is chance:

  | hsdm17 k=4, Pr(same) from | fit made on | formula | formula, mid-p | fitted | fitted, mid-p |
  |---|---|---|---|---|---|
  | overlap | database proteins | 0.24 | 0.43 | 0.16 | 0.31 |
  | overlap | shuffled sequences | 0.24 | 0.43 | 0.32 | 0.58 |
  | database composition | database proteins | 0.38 | 0.55 | 0.22 | 0.39 |
  | database composition | shuffled sequences | 0.38 | 0.55 | 0.40 | 0.58 |

  Only the database composition puts the formula at mid-p inside 0.5 to 2 for hsdm17 on
  shuffled queries (0.55; the overlap gives 0.43).
- One number changed on 2026-12-12: hsdm17 with the overlap, fitted at mid-p, is 0.39
  (2,237 pairs), not 0.40 (2,258). The file committed before came from the run made with
  r_run = 1; the rerun with the fitted r_run ended seven minutes after that commit.

### Shuffled human queries against whole proteomes (2026-12-11)

SCOPe40 domains are a chosen set, so the same question was asked on whole proteomes: does
an E-value of 1 give one chance hit per query in every alphabet? Queries are 2,000 human
proteins (drawn from 20,600), each shuffled keeping its amino-acid pairs
(`shuffle_fasta.py --shuffle-k 2 --seed 1`). A shuffled protein has no relatives, so every
hit is a chance hit. Databases: the mouse (21,989 proteins) and yeast (6,049) reference
proteomes. Exact runs only, no extension and no joining, so the formula columns here
cannot depend on the fit. Scripts: `pilot_run_fitted/prepare_proteome_queries.sbatch`,
`pilot_run_fitted/controls.sbatch` with `tasks_proteome.tsv`,
`scripts/proteome_chance_hits_per_query_figure.py`.

![Chance hits per query at a run E-value of 1, six alphabets, yeast and mouse](../../figures/proteome_chance_hits_per_query_kmerseek_pr173.png)

Chance hits per query at an E-value of 1, formula at mid-p, ± one standard error over the
2,000 queries (all rows, and the plain formula: `tables/proteome_chance_hits_per_query.tsv`):

| database | alphabet, k | default | overlap | database composition |
|---|---|---|---|---|
| yeast | hp_thomas_dill2, 16 | 0.86 ± 0.04 | 1.10 ± 0.06 | 0.92 ± 0.04 |
| yeast | gbmr4, 14 | 1.31 ± 0.05 | 1.85 ± 0.06 | 1.50 ± 0.07 |
| yeast | dayhoff6, 9 | 0.51 ± 0.02 | 0.80 ± 0.03 | 1.37 ± 0.11 |
| yeast | sdm12, 6 | 0.35 ± 0.02 | 0.63 ± 0.03 | 0.66 ± 0.05 |
| yeast | hsdm17, 4 | 0.32 ± 0.02 | 0.63 ± 0.03 | 0.57 ± 0.03 |
| yeast | protein20, 4 | 0.32 ± 0.04 | 0.63 ± 0.04 | 0.53 ± 0.04 |
| mouse | hp_thomas_dill2, 16 | 0.87 ± 0.03 | 1.20 ± 0.07 | 1.05 ± 0.06 |
| mouse | gbmr4, 14 | 1.49 ± 0.03 | 2.23 ± 0.05 | 1.94 ± 0.08 |
| mouse | dayhoff6, 9 | 0.55 ± 0.03 | 0.91 ± 0.05 | 2.60 ± 0.37 |
| mouse | sdm12, 6 | 0.40 ± 0.02 | 0.77 ± 0.04 | 1.09 ± 0.08 |
| mouse | hsdm17, 4 | 0.52 ± 0.04 | 1.06 ± 0.09 | 1.30 ± 0.09 |
| mouse | protein20, 4 | 0.76 ± 0.10 | 1.24 ± 0.14 | 1.85 ± 0.23 |

- Yeast: with the overlap or the database composition, all six alphabets are inside 0.5 to
  2 at mid-p. protein20 with the database composition is at the lower edge: 0.53 ± 0.04,
  and 0.49 without the one query that holds 67 of its 1,051 hits. The default leaves three
  of six below 0.5 (dayhoff6 is at 0.51 ± 0.02). The largest value is 2.9 times the
  smallest with the overlap (1.85 against 0.63) and 2.8 times with the database
  composition (1.50 against 0.53), against 4.2 times for the default: the second half of
  the rule (largest at most twice the smallest) fails for all three.
- Mouse: two values are above 2. gbmr4 with the overlap is 2.23. dayhoff6 with the
  database composition is 2.60, and that value comes from a few queries: six shuffled
  queries have 199 to 349 chance hits each at mid-p, where the default's largest is 36.
  protein20 with the database composition has the same pattern: six queries hold 1,039
  of its 3,708 pairs, and the other 1,994 queries average 1.34 against 1.85 for all.
  protein20 has the pattern with the other two settings too: six queries hold 398 of
  1,528 pairs with the default and 615 of 2,470 with the overlap. Without those six
  queries both values stay inside 0.5 to 2 (0.57 and 0.93).
- gbmr4 is the highest alphabet in five of the six columns above. On mouse with the
  database composition dayhoff6 is higher (2.60 against 1.94).
- The fitted columns (fit on database proteins) are 0 to 0.25 chance hits per query for
  every alphabet but hp_thomas_dill2 (0.51 to 0.88): the fit made on real proteins sets
  the E-value far too high.
- The last mouse searches finished on 2026-12-11 (hsdm17 with 512 GB, Sherlock jobs
  55549799, 55549800 and 55549803; protein20 with the default, job 55549806). hsdm17 is
  inside 0.5 to 2 at mid-p with all three settings, and so is protein20 with the default.
  hsdm17 with the default is at the lower edge: 0.52 ± 0.04, and 0.499 without the one
  query that holds 42 of its 1,039 hits.
  The count of values above 2 stays at two. The largest mouse value is 2.9 times the
  smallest with the overlap (2.23 against 0.77), 2.5 times with the database composition
  (2.60 against 1.05) and 3.7 times with the default (1.49 against 0.40), so the second
  half of the rule fails on mouse too. With the overlap and the database composition,
  hsdm17 has some queries with many chance hits, but they do not decide the verdict:
  queries with 20 or more chance hits at mid-p hold 506 of 2,113 pairs (12 queries, 24%)
  with the overlap and 564 of 2,590 (17 queries, 22%) with the database composition.
  Without those queries the values stay inside 0.5 to 2 (0.81 and 1.02).
- Not done: all 20,600 human proteins as queries; a fit on shuffled sequences for the
  proteome databases.

#### Overlap that fades as the run grows (`region-length-scaled`, 2026-12-13)

The overlap fixes ordinary regions but calls a low-complexity chance match significant:
the DSPP decoy against TBC1D10B goes from a run E-value of 7.5 to 1.7e-4 (kmerseek
PR 174). `--pr-same-from region-length-scaled` (kmerseek PR 175) applies the overlap only
to the part of a region's count that comes from the two whole proteins, so its effect fades
as the region's agreeing positions grow. A region with A
agreeing positions and alpha pseudo-counts gets the overlap raised to alpha / (A + alpha).
That leaves the DSPP decoy at 3.9. The rule was set before these runs: 0.5 to 2 chance
hits per query at mid-p.

These searches ran with kmerseek at the pilot's source (seanome/kmerseek commit bb66e4f)
plus `pilot_run_fitted/region_part_scaled.patch`, under the setting's first name,
`region-part-scaled`; the table files were renamed to the new name afterwards.
The patch holds the non-test lines of
kmerseek commit ec8bb66, and the binary was built on Sherlock in job 55732080. They read
the default index, whose fit was made with `region`. So only the formula columns (run and
mid-p) are this setting's own. Its fitted columns are left out of the tables.

Chance hits per query at an E-value of 1, formula at mid-p, ± one standard error:

| database | alphabet, k | default | overlap | overlap fading with run length |
|---|---|---|---|---|
| yeast | hp_thomas_dill2, 16 | 0.86 ± 0.04 | 1.10 ± 0.06 | 0.87 ± 0.04 |
| yeast | gbmr4, 14 | 1.31 ± 0.05 | 1.85 ± 0.06 | 1.43 ± 0.05 |
| yeast | dayhoff6, 9 | 0.51 ± 0.02 | 0.80 ± 0.03 | 0.61 ± 0.03 |
| yeast | sdm12, 6 | 0.35 ± 0.02 | 0.63 ± 0.03 | 0.51 ± 0.02 |
| yeast | hsdm17, 4 | 0.32 ± 0.02 | 0.63 ± 0.03 | 0.55 ± 0.02 |
| yeast | protein20, 4 | 0.32 ± 0.04 | 0.63 ± 0.04 | 0.55 ± 0.04 |
| mouse | hp_thomas_dill2, 16 | 0.87 ± 0.03 | 1.20 ± 0.07 | 0.89 ± 0.03 |
| mouse | gbmr4, 14 | 1.49 ± 0.03 | 2.23 ± 0.05 | 1.63 ± 0.03 |
| mouse | dayhoff6, 9 | 0.55 ± 0.03 | 0.91 ± 0.05 | 0.65 ± 0.03 |
| mouse | sdm12, 6 | 0.40 ± 0.02 | 0.77 ± 0.04 | 0.60 ± 0.03 |
| mouse | hsdm17, 4 | 0.52 ± 0.04 | 1.06 ± 0.09 | 0.87 ± 0.07 |
| mouse | protein20, 4 | 0.76 ± 0.10 | 1.24 ± 0.14 | 1.09 ± 0.12 |

SCOPe40, different-fold hits per query at an E-value of 1, mid-p
(`tables/scope40_run_fitted_repair.tsv` and the `.shuffled.` counts files):

| queries | alphabet, k | overlap | overlap fading with run length |
|---|---|---|---|
| 5,713 real | protein20, 4 | 0.74 | 0.65 |
| 5,713 real | hsdm17, 4 | 0.54 | 0.45 |
| 5,713 real | hp_thomas_dill2, 16 | 0.83 | 0.77 |
| 15,177 shuffled | protein20, 4 | 0.61 | 0.52 |
| 15,177 shuffled | hsdm17, 4 | 0.43 | 0.36 |
| 15,177 shuffled | hp_thomas_dill2, 16 | 0.71 | 0.65 |

- Proteomes: all 12 searches are inside 0.5 to 2. Mouse gbmr4, which the overlap put at
  2.23, is 1.63. Yeast sdm12 is at the lower edge: 0.51 ± 0.02, and 0.4997 without the
  one query that holds 28 of its 1,027 hits. The next lowest are yeast hsdm17 and
  protein20 at 0.55. Mouse hsdm17 (Sherlock job 55733443, finished 2026-12-13) is 0.87 ± 0.07.
- SCOPe40: hsdm17 misses on both query sets (0.45 real, 0.36 shuffled). The overlap
  missed only on shuffled (0.43). The other four are inside 0.5 to 2. So 16 of the 18
  searches meet the rule, the same count as the overlap (16 of 18), which misses mouse
  gbmr4 and shuffled SCOPe40 hsdm17 instead.
- The largest value is 2.8 times the smallest on yeast (1.43 against 0.51) and 2.7 times
  on mouse (1.63 against 0.60). As with every setting, the second half of the rule
  (largest at most twice the smallest) fails.
- In most of these searches the chance hits are not piled on a few queries: queries with
  20 or more chance hits at mid-p hold 0 to 6% of all chance hits in every proteome
  search with this setting except mouse protein20 and mouse hsdm17. In mouse protein20,
  10 queries hold 28%, against 9 queries and 31% with the default, 11 queries and 30%
  with the overlap and 22 queries and 41% with the database composition. In mouse
  hsdm17, 9 queries hold 18% (313 of 1,737 pairs), against 6 queries and 15% with the
  default, 12 queries and 24% with the overlap and 17 queries and 22% with the database
  composition. Without those 9 queries mouse hsdm17 is at 0.72 chance hits per query.

