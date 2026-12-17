# QFO clade exclusions: order and class

Use **order and class** exclusions for each of the 78 QFO proteomes. Olga narrowed
the original five-level Swiss-Prot plan to these two levels on 2026-12-17. The separately added Botryllus proteome is outside this experiment.

The source is Claude's Swiss-Prot plan in
[benchmark Methods, section 10](https://github.com/seanome/2024-kmerseek-analysis/blob/e210656edeec3ced906b4a123b22db573332ccd5/docs/benchmark_methods_headers.md#10-proteins-other-tools-find-nothing-for).
That plan describes the five-level experiment as planned, not run, on 2026-12-03.
The existing Swiss-Prot pipeline removed one named clade, normally the query's class.

## What is prepared

`design/exclusions.tsv` contains all 156 requested comparisons. With the local NCBI
2026-09-13 taxonomy snapshot, 153 have a defined rank, spanning 132 distinct excluded
taxa. Three retain an explicit `unavailable_rank` status. `design/summary.json` lists them
and records SHA-256 hashes of every input. The table is a design, not an execution log.

Each exclusion removes all descendants of the selected order or class, including
subspecies and strains. Merged taxonomy identifiers
are resolved while the original QFO FASTA filename is retained. Missing ranks are never
replaced with nearby ranks. Proteomes sharing an excluded taxon share a model key;
model caches must additionally include training-data and software hashes.

## Training data still needed

The local Pfam seed file has 30,134 families and 1,646,118 sequence regions.
Of these regions, 517,357 have mapped group mnemonics beginning with `9`, and another
16,058 have mnemonics absent from the local UniProt species list. These are counts of
regions, not unique proteins. Only accession annotations (`AC`) occur in its per-sequence
metadata. Do not use the mnemonic alone to decide whether a sequence is outside a clade.

For example, `A0A0D2IQE1_9EURO/415-535` has a class-level mnemonic, but its
[UniProt accession](https://rest.uniprot.org/uniprotkb/A0A0D2IQE1.json)
identifies *Fonsecaea multimorphosa* CBS 102226, taxon 1442371, sequence version 1.
That lookup was checked on 2026-12-17. Recover and freeze accession-to-taxon mappings
for every seed protein before training. Unknown mappings must stop a build; retaining
them would allow excluded-clade training sequences into the models.

## Execution design

1. Pin matching Pfam seed/model releases and taxonomy; establish exact taxonomy for
   every seed accession. The local seed release is not yet confirmed.
2. For each distinct excluded taxon, remove all descendant training sequences from
   each seed alignment. Record the kept/removed membership and families left empty.
3. Rebuild Pfam profile hidden Markov models from the retained alignments. Add an
   unfiltered rebuilt control to separate rebuilding effects from clade removal.
4. Validate detection thresholds using only retained clades. Original curated Pfam
   thresholds are not automatically valid for modified models. Report raw scores
   separately from thresholded annotations.
5. Search each QFO proteome against its corresponding models. Preserve proteins with
   no hits and families without remaining training examples in the denominators.
6. Measure pilot time and memory on Sherlock before sizing the full experiment.

This implements the requested exclusion design, not a complete retraining of
InterProScan 6. InterProScan's member databases require separate training procedures.
Pfam is the first proposed component; other components have not been rebuilt.
If modified models are integrated into InterProScan 6, disable the Matches API so
cached annotations from the original models cannot enter the experiment.

**No models have been trained and no search jobs have been launched.** This PR contains
preparation and data checks only. Accession taxonomy, release pinning, model building,
threshold validation, and integration with InterProScan remain unfinished.

## Reproduce the preparation

Run from this directory with the repository's QFO registry and an NCBI taxdump:

```text
python prepare.py --registry ../../nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv --nodes /path/to/nodes.dmp --names /path/to/names.dmp --merged /path/to/merged.dmp --outdir design
python audit_seed_taxonomy.py --seed /path/to/Pfam-A.seed.gz --speclist /path/to/speclist.txt --output design/seed_taxonomy_audit.json
python -m unittest discover -s . -v
```

The scripts use only Python's standard library. The tests cover both levels,
strain-to-order/class resolution, shared clades, missing ranks, merged IDs, cycles,
unknown taxonomy IDs, duplicate proteomes, and an unexpected proteome count.
