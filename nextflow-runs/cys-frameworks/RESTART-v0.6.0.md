```mermaid
flowchart LR
  A["Old run traces"] --> B["Prepare separate v0.6.0 runs"]
  C["Published v0.6.0 image digest"] --> B
  B --> D["Check version and search interface"]
  D --> E["Cys2 pilot and six-alphabet pilot"]
  E --> F["Inspect new resource use before full cys2 run"]
  F --> G["Rank by region E-value"]
```

The restart is prepared, not submitted. PR 173 is excluded, as Olga confirmed on
2026-12-16. The current scope includes PRs 174–179; PR 179
removes the Poisson columns and keeps pairs with a minimum region E-value at most
10 by default. The reducer accepts both old and new schemas and retains null
Poisson diagnostics when the new CSV has no such columns. It still requires
`region_evalue` and refuses an all-unfitted ranking.

At preparation time, release PR 178 was open, and GitHub returned 404 for both the
`v0.6.0` tag and release. A version string on a development build is insufficient:
use the published image's immutable digest after checking the release provenance.
Do not merge or publish the release as part of this preparation.

## Runs prepared

- `cys2-pilot`: five cys2 settings, k12/16/20/24/28, Cnidaria, 20,000 sampled
  non-toxins and up to ten queries per framework.
- `alphabet-pilot`: 23 settings across the six other alphabets, with the same
  sampled Cnidaria reference and query limit.
- `cys2`: the five cys2 settings across Arthropoda, Cnidaria and Mollusca;
  15 indexes and 15 searches. This does not rerun the historical cys_hp3 settings.

Each preparation requires a new output directory. It does not reuse Nextflow's
October cache or overwrite old hits or reductions. Controls are rerun in the new
folder with their original image pins. The old results are not current v0.6.0
measurements. Keep reduced tables separate as well; do not overwrite the data
used by notebook 365 until its loading paths and labels are updated.

## Preparation interface

`make prepare-v060` invokes `scripts/prepare_cys_v060.py`. It never calls `sbatch`.
Set these Make variables on Sherlock in this pipeline's checkout:

| Variable | Value |
| --- | --- |
| `V060_HISTORY` | Existing `$SCRATCH/2024-kmerseek-analysis-cys-frameworks/nextflow-runs/cys-frameworks` directory |
| `V060_MODE` | `cys2-pilot`, `alphabet-pilot`, or `cys2` |
| `V060_OUT` | A new directory under `$SCRATCH`, separate for each mode |
| `DATA` | `$SCRATCH/data/cys-frameworks` |
| `V060_IMAGE` | Published `docker.io/olgabot/kmerseek@sha256:<digest>`; omit for resources only |

The output contains selected settings, measured resource requests and trace
checksums. With an image digest it also contains `run.sbatch`. Run shell syntax
and Nextflow configuration checks in that directory before submission. Regenerate
this preparation from current traces immediately before submitting a job; a saved
resource table is not a substitute for reading new failures. Never generate from
a checkout that another running job may modify. Push the code and use that commit
on Sherlock first.

The job checks `kmerseek 0.6.0`, requires `--max-evalue`, and rejects the removed
`--max-query-pvalue` interface before starting Nextflow 25.04.7. These are interface
guards, not proof of the image's source commit. The search uses the release's
E-value cutoff of 10 and probability rule `region-length-scaled`. Neither legacy
Poisson filtering nor PR 173's fitted run constants are restored.

The generated configuration removes the obsolete Slurm account option and sizes
CPU allocation to the discovered partition memory-per-core limits. It stops on a
failed index or search rather than silently continuing with missing settings.
Retrying requires diagnosis and a fresh preparation. Other processes retain the
existing pipeline settings. At final scoring, check that all 15 full cys2 search
files exist and that all expected queries are represented in the scoring denominator.

## Resource evidence and limits

The trace snapshot is from Sherlock, read 2026-12-16. The full cys2 run finished
on 2026-10-18. The other-alphabet pilot finished on 2026-12-13 with 23 successful
searches; gbmr4 k8 failed at 4 GB and succeeded after retry. The earlier handoff's
statement that this pilot had not run was stale.

Requests use the latest successful measured task for each setting and clade,
retain its allocated memory and time, and increase them to at least 1.3 times peak
memory and 1.5 times runtime. A later unresolved failure, absent measurement,
request above 500 GB or walltime above 24 hours blocks preparation. Old 700-GB
index failures are superseded by later successful indexes from the fixed build.
This predicts resources from old builds; it does not establish v0.6.0 resource use.

| Full cys2 task | New first request | Evidence |
| --- | --- | --- |
| All indexes | 32 GB, 4 h, 8 CPUs | All 15 completed with 32-GB allocations |
| Arthropoda k12 search | 461 GB, 4 h | 354.2-GB peak; 360-GB successful allocation |
| Mollusca k12 search | 360 GB, 6 h | 3 h 20 m 48 s runtime; 360-GB successful allocation |
| Cnidaria k12 search | 360 GB, 4 h | 180-GB first attempt failed; 360 GB succeeded |
| Cnidaria k16 search | 256 GB, 4 h | 120-GB/2-h attempt failed; 256 GB/4 h succeeded |
| Cnidaria k20 search | 150 GB, 4 h | 75-GB first attempt failed; 150 GB succeeded |

First usable v0.6.0 results require the published image and the pilots. Their
queue wait cannot be predicted from these traces. If the full k12 searches delay
results, inspect the completed k16–k28 outputs first and label k12 as pending.
Do not launch the six-alphabet full-reference run from pilot-sized requests.

## Validation

Local tests exercise new CSVs without Poisson columns, old CSVs with saturated
Poisson scores, E-value order, nulls last, all-unfitted rejection, required E-value
columns, missing history, and unresolved failures. Resource preparation was also
run against the real traces for all three modes. Seven regression tests passed.
Generated shell syntax was checked. Resource preparation ran under Sherlock's Python 3.6.8, and its configuration parsed under
Sherlock's Nextflow 25.04.7. No v0.6.0 binary or real search was
run, and no scheduler job was submitted. Dynamic resource closures and container
execution still need a Sherlock pilot before the full run.
