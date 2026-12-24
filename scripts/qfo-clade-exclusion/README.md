# Matched Pfam and Swiss-Prot clade exclusions

Use **order, class and subphylum** for both experiments, as Olga requested on
2026-12-17. Both manifests use the same NCBI taxonomy archive dated 2026-12-01.
A missing rank stays unavailable; it is never replaced with phylum or another rank.

The original [Swiss-Prot plan, section 10](https://github.com/seanome/2024-kmerseek-analysis/blob/e210656edeec3ced906b4a123b22db573332ccd5/docs/benchmark_methods_headers.md#10-proteins-other-tools-find-nothing-for)
proposed species, genus, family, order and class. The broader three-level plan here
supersedes those settings for the new runs. The historical five-level examples remain
in [examples.md](examples.md) to explain what each exclusion removes.

## Shared comparisons

- Pfam: all 78 QFO proteomes, 234 requested comparisons, 189 available, 146 distinct
  excluded taxa. Missing: three class ranks and 42 subphylum ranks.
- Swiss-Prot: preserve all 13 existing query organisms, including the separately added
  organisms in its registry. There are 39 requested comparisons and 35 available.
- `design/exclusions.tsv` and `design/swissprot_exclusions.tsv` identify each excluded
  taxon, its rank, query FASTA, and availability. `design/summary.json` records input hashes.
- Merged taxonomy IDs are resolved without changing original FASTA filenames.
  Every exclusion includes all descendants, including subspecies and strains.

For mouse the levels are Rodentia, Mammalia and Craniata; for fruit fly, Diptera,
Insecta and Hexapoda; for E. coli, Enterobacterales, Gammaproteobacteria and unavailable.

## Pfam workflow

`main.nf` runs three visible stages: recover seed taxonomy, rebuild models after clade
removal, and search query proteins. It uses HMMER 3.4 directly. This is the Pfam-only
experiment, not a claim that every InterProScan member database has been retrained.

The seed is pinned to Pfam 38.2. Its MD5 matches the official checksum:
`7a37e1237d5d20c35b236c9f5a9ac797`. The NCBI archive SHA-256 is
`1efbd2880906ec84aa120f803b381be4dbd310ffffaa6935c63f9d4e80df5d53`.
The Slurm launcher downloads these public inputs and checks both hashes.

Training accessions are mapped through UniProt's direct-accession endpoint. Retired
accessions use UniSave records matching the seed's sequence version. Archived entry
versions, URLs and hashes are retained. A missing mapping or unknown taxonomy ID stops
training. The live one-family check recovered all 151 seed accessions, including 21
retired entries. `design/seed_taxonomy_audit.json` documents why short organism mnemonics
alone are insufficient.

An unfiltered rebuilt library is included as a control. Every family records retained
and removed sequence counts; empty families are marked `no_training_sequences`.
The original seed alignment and family definitions are retained, so this experiment
does not remove every historical influence of the excluded clade on Pfam curation.

Curated gathering thresholds are omitted from rebuilt models. Searches collect raw
scores with reporting E-value 1000 and a fixed model-count search space within each run.
These are **not calibrated annotations**. Threshold validation using retained clades is
still required before reporting annotation accuracy.

The default compatibility pilot uses the first 100 seed families and the first 1,000
proteins of mouse, fruit fly and E. coli. It is not a biological benchmark result.
Zero limits select all families or all query proteins; an empty labels string selects
all manifest queries. Full execution must be sized from pilot traces first.

`run-pilot.sh` refuses to run outside a Slurm allocation. It uses one allocation with
four CPUs and a 12 GB local-executor budget, plus up to 2 GB for the Nextflow head.
The first pilot request is four CPUs, 16 GB and four hours. There is no prior trace for
this new training workflow; this is an initial conservative estimate, not a measured
runtime or a guarantee of completion. Traces, report and timeline are enabled.

## Swiss-Prot ablation update

`swissprot_plan.py` writes one registry and Nextflow configuration per requested rank.
It preserves the existing query organisms, FASTA paths and other registry metadata.
It replaces each row's `annotate_clade`, records the excluded taxon ID, and disables
unavailable rows. Generated configurations use separate rank output directories.

These configurations target the existing `invertebrate-dark-set` pipeline, inspected
at commit `f91bcee6` on `olgabot/dark-clade-06`. That workflow already accepts `--registry`
and resolves each species' `annotate_clade`. Its sequence search settings are unchanged.
Generate the configurations into a fresh launch directory and run there, with the
existing Sherlock/resource settings. Do not reuse reference caches across different
Swiss-Prot releases. The updated reference builder uses source taxonomy IDs from OX records, mapped through
the pinned NCBI taxonomy. Unresolved IDs stop preflight before search.

`design/swissprot/plan.json` lists all included and unavailable queries. The generated
configuration files are prepared; no Swiss-Prot rerun is claimed here.

## Validation

Unit tests cover shared ranks, strains, merged IDs, missing ranks, taxonomy cycles,
duplicate query rows, interleaved Stockholm alignments, exact clade removal, empty
families, unresolved training accessions, registry preservation, and host-named viruses.
Black and shell syntax checks are also run. The actual pilot status is recorded
separately in `RUN_STATUS.md`; the comparison manifests are not execution logs.

## Shared kmerseek grid

[The grid audit](GRID_AUDIT.md) compares the observed 0.6 settings with the revised
224 pairs across 24 alphabets. `data/kmerseek_benchmark_grid.tsv` is the source;
`scripts/benchmark_grid.py` exports workflow-specific settings. Both new launchers
check their generated files before starting. SCOPe can load
`nextflow-runs/shared/benchmark-grid.config` as an explicit configuration; the common launch adapter loads it without changing historical launch files. Historical results keep their original settings.
