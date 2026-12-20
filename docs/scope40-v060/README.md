# SCOPe40 figures with kmerseek 0.6.0

These figures reuse Claude's plotting functions from PR 230, commit
`ff7d1ad265ebd4848eda84c3e3502b788b4acf4b`. Their layouts, colours, panel
choices and comparison tools are retained. The kmerseek inputs come from
PR 238's completed run, image `olgabot/kmerseek:0.6.0-rc1-py`; the executable
reports version 0.6.0. No sequence searches were rerun for this update.

## Figures

- [scope40_roc_curves](scope40_roc_curves.png) ([SVG](scope40_roc_curves.svg), [PDF](scope40_roc_curves.pdf)): the original six sensitivity and precision–recall panels.
- [scope40_tools_and_kmerseek_settings_by_superfamily](scope40_tools_and_kmerseek_settings_by_superfamily.png) ([SVG](scope40_tools_and_kmerseek_settings_by_superfamily.svg), [PDF](scope40_tools_and_kmerseek_settings_by_superfamily.pdf)): all 1,696 settings,
  in the original three-panel layout. The family-sorted variant is also exported.
- [scope40_kmerseek_only_pairs_where](scope40_kmerseek_only_pairs_where.png) ([SVG](scope40_kmerseek_only_pairs_where.svg), [PDF](scope40_kmerseek_only_pairs_where.pdf)): query superfamilies, alphabet agreement,
  and where Foldseek ranked the pairs.
- [scope40_ploop_shared_kmers](scope40_ploop_shared_kmers.png) ([SVG](scope40_ploop_shared_kmers.svg), [PDF](scope40_ploop_shared_kmers.pdf)): motif overlap counts, shared-k-mer positions,
  and the six original protein-pair examples.
- [scope40_class_enrichment](scope40_class_enrichment.png) ([SVG](scope40_class_enrichment.svg), [PDF](scope40_class_enrichment.pdf)): the original class-enrichment panels supplied
  in the additional SVG.

Each figure has SVG, PNG and PDF exports. The illustrative “3 of 4 family
members = 75%” schematic in the screenshot contains no version-specific
measurements and does not need a data update.

## What was retained and what was recomputed

The all-settings figure uses the new aggregate score table. Its seven tool
comparators and published-file markers are the original PR 230 values.
Each highlighted alphabet setting is selected independently at each level,
as in the original figure.

The curves and class-enrichment panels select each alphabet's best 0.6
superfamily setting. The unique-pair and P-loop panels retain the original
16 search settings across nine alphabets. The union contains 31 searches;
`selections.json` records every choice. Pair counts include all 15,177 query
domains. The sensitivity curves use the 5,713 published reference queries;
precision–recall uses the original scorer's 5,737 eligible queries.

The original scoring conventions remain explicit. Sensitivity curves divide
superfamily and fold counts by the Foldseek script's denominators, including
its extra one. Aggregate kmerseek scores omit that extra one and use trapezoid
integration rather than the arithmetic mean. Those panels therefore should
not be treated as numerically identical measures. Family means are checked
against aggregate scores with tolerance 0.0002 for the integration difference.

Every curve, unique-pair count and motif count for kmerseek is recomputed from
the 0.6 pair tables. Seven comparator true-pair lists come from the earlier
matched-database runs. Foldseek sequence identifiers are corrected with the
original scorer's name rule. Foldseek ties are identified by equal scores,
rather than by arbitrary ordering within a tied score.

No 0.6 shuffled-query results were available. The unique-pair figure labels
these controls as unavailable and omits their markers. It does not substitute
older controls or treat missing controls as zero. Unique-pair counts alone
therefore do not establish recovery above chance.

Shared k-mers are recomputed from the real sequences using the original
alphabet definitions and Walker A pattern. They are not reported extension
coordinates. If an original example no longer qualifies as a 0.6-only pair,
its protein schematic is retained and explicitly marked; no shared-k-mer
marks from an older search are carried into that row.

## Rebuild

From this checkout, run `python scripts/scope40-v060/rebuild.py` to redraw all
figures from committed derived tables. Use `--aggregate-only` to redraw just
the all-settings figures. The plotting environment needs Polars, NumPy,
matplotlib, seaborn and Pillow, with Arial available for final PDF export.

To recollect, pass `--inputs /path/to/inputs --fasta /path/to/SCOPe40.fa`.
The input folder contains `scope40_v060_auc.tsv`,
`foldseek.default.real.hits.tsv.gz`, `tools/` with the seven comparators'
derived files, and `curves/` with the 31 new search outputs.
`scripts/scope40-v060/score_existing.sbatch` generates those new outputs on
Sherlock from the existing pair tables, using the unmodified PR 230 scorer.
Submit it from the repository root, or set `REPO` to the checkout; it reads
the scorer and `tasks.txt` from there.

`provenance.json` records hashes of all collected inputs. The aggregate table
is required to match SHA256
`71d51f367481d1c46648fc3fef536c849dee5baa34a7a433265677e56e2d10e4`.
The scoring job is 56234742; job 56235967 corrects the one exact search to
rank by Jaccard similarity. Extension searches rank by region E-value. It requests eight CPUs, 48 GB and one hour,
based on prior scoring array 55162554: maximum 26 GB and 74 seconds per input.
The 31 inputs are processed in one job to avoid scheduling many short jobs.

## Validation

The original scoring tests and a false-positive-first tie example are checked.
The motif categories reproduce the original 625 / 68 / 151 counts and also
handle changed totals. Collection checks unique pairs, domain classification,
possible-pair bounds and all 23 family scores against the aggregate table.
Run `python scripts/scope40-v060/validate.py` to check the derived tables and exports.
Final execution and export checks are recorded in `validation.json`.

## Prepared shuffled-query controls

The requested control plan uses the same 16 searches as the unique-pair figure.
`shuffled_searches.txt` supplies the exact list to PR 238's existing Nextflow
control target. Queries retain dipeptide counts (shuffle k=2, seed 1); targets
and the calibrated 0.6 indexes remain real sequences. All 16 index directories
and required calibration markers were checked on Sherlock.

`shuffled_resource_history.tsv` records measured memory and time for these
16 real-query searches. All completed on their first attempt. Proposed asks
retain at least their previous allocations, 1.5 times measured memory and
three times measured runtime. Shuffled-query resource use has not been measured.
The existing launch target refreshes its resource measurements before submission.

`scripts/scope40-v060/prepare_controls.sh` runs only `make -n`: it prints the
plan and never submits work. It takes the path of the PR 238 checkout and
requires Sherlock's SCRATCH environment variable. Output and launch directories
are separate from the real-query run and the broader 48-search control plan.
No control searches were launched in this update.
