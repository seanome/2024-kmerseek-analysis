# SCOPe40 MMseqs2 baselines, all side by side

Every MMseqs2 search of SCOPe40 we have, scored the same way, so the paper can say which one
it compares against and why.

The searches are the 5,713 benchmark queries (the NAME column of
`data/tea_scope40_rocx_files/foldseek.rocx`) against all 15,177 domains of ASTRAL SCOPe 2.08
at 40% identity, with MMseqs2 18.8cc5c (biocontainers image
`sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef`). When MMseqs2 searches
each query against the domains, a query's hits do not depend on the other queries, so searching only the scored queries
gives the same per-query result as searching all against all. This may not hold for the
`--exhaustive-search 1` row: there MMseqs2 swaps query and target (point 5), so the 5,713
queries become the searched database; that row was not checked against an all-against-all run.

"Sensitivity" is, per query, the share of its true matches found before the first hit from
another fold, averaged over the queries. The table uses Foldseek's denominators, the scale of
the TEA authors' `.rocx` files; `tables/mmseqs2_scope40_runs.tsv` also has the scale the rest
of the repo reports (`*_repo_lol`, LoL-align's denominators).

## Result

| run | command | family | superfamily | fold |
|---|---|---|---|---|
| AWS run's command (rerun; July output not kept) | `-s 7.5 -e 10 --max-seqs 300` | 0.326 | 0.130 | 0.0005 |
| scope40-hitlists run, 2026-12-08 | `-s 7.5 --max-seqs 2000 -e 10000` | 0.326 | 0.130 | 0.0005 |
| Foldseek paper's command | `-a -s 7.5 -e 10000 --max-seqs 2000` | 0.326 | 0.130 | 0.0005 |
| `--exhaustive-search 1` | `-a -s 7.5 -e 10000 --exhaustive-search 1` | 0.325 | 0.130 | 0.0004 |
| **no prefilter** | `-a -s 7.5 -e 10000 --prefilter-mode 2` | **0.409** | **0.172** | **0.0008** |
| TEA authors' `mmseqs.rocx` | not stated | 0.403 | 0.172 | 0.0008 |

Scored by `../scope40-hitlists/bin/score_hitlist.py`. Foldseek's own `bench.noselfhit.awk`,
which takes hits in the order MMseqs2 wrote them instead of breaking bit-score ties against
the tool, gives up to 0.009 more on every row (`*_awk` columns).

![MMseqs2 SCOPe40 runs](tables/mmseqs2_scope40_runs.png)

What this shows:

1. Every run with the prefilter on gives the same numbers (family 0.325 to 0.326), whatever
   the E-value cutoff or hit cap. The prefilter, not `-e` or `--max-seqs`, sets the result.
2. Turning the prefilter off raises family sensitivity from 0.326 to 0.409 and superfamily
   from 0.130 to 0.172.
3. The no-prefilter run is the closest of our runs to the TEA authors' MMseqs2 file, but does
   not match it exactly. How their file was scored is not known. Scored by
   `score_hitlist.py`, the no-prefilter run gives 0.409 against their 0.403 at family and 0.172
   against 0.172 at superfamily; scored by Foldseek's awk, 0.418 against 0.403 and 0.178
   against 0.172. Query by query (awk scores), 80% of family values are identical (Pearson r
   0.97); for the prefilter-on runs, 53% (r 0.86)
   (`tables/mmseqs2_scope40_agreement_with_tea_file.tsv`). So their file was most likely made
   without the prefilter, or with something close to it.
4. The Foldseek paper's own MMseqs2 run kept the prefilter on
   (`scopbenchmark/scripts/runMMseqs.sh` in steineggerlab/foldseek-analysis), on a different
   database: SCOPe 2.01, 11,211 domains, with MMseqs2 13-45111. Only 2,426 of our 5,713
   queries are in that set, so its numbers cannot be put on this table.
5. `--exhaustive-search 1` does not turn the prefilter off for a sequence search. MMseqs2 18
   swaps query and target and still runs the prefilter, capped at 300 hits per query
   (search log: `Prefilter mode 0`). Only `--prefilter-mode 2` aligns every pair (6,962 hits
   per query at the median, against 152 with the prefilter).
   `nextflow-runs/deep-twilight-controls` uses `--exhaustive-search 1` as if it were exhaustive;
   it also sets `--max-seqs 100000`, so the 300-hit cap seen here does not carry over to it.

## Run

```bash
# Sherlock, from this folder
make pilot     # 200 queries, every setting: 25 s on 16 cores
make full      # 5,713 queries, every setting: 2 min 20 s on 16 cores, peak 4.8 GB
# laptop
make fetch     # hit lists into ./hits (no_prefilter is 169 MB; not committed)
make compare   # tables/*.tsv and the figure
```

Measured on Sherlock, 2026-12-19, 16 cores: `--prefilter-mode 2` took 71 s and 0.6 GB for
the 5,713 queries and wrote 39,193,404 hits; each prefilter-on setting took 5 to 15 s and
0.9 GB.

Files: `run_mmseqs.sh` (one setting), `pilot.sbatch`, `full.sbatch`, `runs.tsv` (each run's
command, version, database and source), `compare_mmseqs2_runs.py` (scoring and figure).
Hit lists stay on Sherlock in `$SCRATCH/scope/results-scope40-mmseqs2-baselines/full`; the
scope40-hitlists one is in `$SCRATCH/scope/results-scope40-hitlists/hits`. Foldseek's awk
script is downloaded at a pinned commit (`make bench.noselfhit.awk`), because the
foldseek-analysis repository has no license file.

Not known: the TEA authors' exact command (their paper's methods were not reached), and the
Foldseek paper's MMseqs2 numbers on its own database (in its Fig. 2 and Supplementary Fig. 4,
not read).
