# Run status

Observed 2026-12-17. Both current jobs were PENDING, with no Slurm start-time estimate.
No new training or search results have been produced.

| Experiment | Job | Scope | Code |
| --- | --- | --- | --- |
| Pfam compatibility pilot | 56194634 | 100 families, 1,000 proteins each from mouse, fly and E. coli | 18e2c3fa |
| Swiss-Prot ablation | 56195335 | 13 order, 13 class, 9 subphylum comparisons | launcher e81473e8; workflow f91bcee6 |

## Pfam

The original job 56184229 failed after 2m54s, before any training: Nextflow reported
`No such variable: key` while evaluating a process tag. Both downloaded input checksums
passed. Commit 18e2c3fa defers that tag until task inputs bind. A cluster Nextflow preview
then passed for all three stages, and the corrected job was submitted.

Launch directory: `$SCRATCH/pfam-clade-20261217/pilot-200ed2b5`.
Allocation: four CPUs, 16 GB, four hours. This is an initial estimate; no training trace
exists yet. First scores are expected within that allocation if the pilot succeeds,
plus queue time. The full 78-proteome run has not been submitted.

## Swiss-Prot

Root: `$SCRATCH/swissprot-clade-20261217`.
Driver allocation: four CPUs, 16 GB, seven days, normal partition with long QOS.
The first submission without long QOS was rejected; it created no job.

The driver verifies input hashes and query counts, checks every requested exclusion
against Swiss-Prot OC lineages, and measures earlier sequence-search traces before
starting the three workflows. It writes `preflight.json`, `resources.config`, and a
resolved configuration under each rank. These checks are queued, not yet passed on
Sherlock. A check failure stops the searches.

The Swiss-Prot flat file was missing at the historical cluster path. The exact saved
local snapshot used for the exclusion examples was transferred with SHA-256
`9dbe6dee59163d4c47ff450e6923b71c5063f0f8d45503012846e1c439a71fd3`.
The oyster registry lacked a FASTA path; its saved UniProt 2026_03 proteome was transferred
from `why-numbers/2026_03/UP000005408_29159.fasta.gz`, SHA-256
`9dab4d1e11d5cd2193f82ca071a3ff00fce72730b910dc6dd110dc3289252830`.
The preflight creates runtime registries with that path and hashes every query FASTA.

Search methods: phmmer, three-iteration jackhmmer, and three-iteration MMseqs2.
Existing reporting E-value 10 and calling E-value 0.001 are retained. Kmerseek, disorder,
and length-comparison analyses are not launched. Each rank has separate reference and
hit caches, preventing results from another exclusion level from being reused.

First requests: phmmer/MMseqs2 16 CPUs, 64 GB, at least four hours; jackhmmer 16 CPUs,
64 GB, at least 24 hours. Earlier completed searches used substantially less memory;
the longest observed jackhmmer trace was several hours. Runtime requests are raised to
1.5 times the largest measured duration if needed. Reference building and summaries use
four CPUs and 32 GB. Each workflow allows 50 queued tasks and five submissions per minute.
Historical failed/aborted rows are retained in the audit; missing old task directories
prevented diagnosis of every historical failure, so zero future failures is not claimed.

First usable results will be individual completed species/rank summaries. Queue time is
unknown; the complete experiment may take days. Smaller proteomes are submitted first.
For an earlier readout, inspect their completed MMseqs2 outputs separately, clearly
labelled as one search method rather than the three-method dark set.

Local validation: 15 unit tests passed, including missing-clade refusal and oyster path
resolution; Black, Python compilation, shell syntax and whitespace checks passed.
The full Swiss-Prot workflow has not yet been tested end to end with these new levels.
