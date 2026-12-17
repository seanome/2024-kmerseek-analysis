```mermaid
flowchart LR
  A["Published 0.6.0-rc1 image"] --> B["Verify digest and source commit"]
  B --> C["Cys2 and six-alphabet pilots"]
  C --> D["Inspect E-values and measured resources"]
  D --> E["Full cys2 rerun"]
```

Olga requested the published `0.6.0-rc1` container on 2026-12-16. A final GitHub
release tag is not required for this run. PR 173 remains excluded.

Docker Hub reports an amd64 image with digest
`sha256:98977313015c5894cf19108e8f70115ae1b336926b3cd6edfceb1394c037ff20`.
Its image labels and `/etc/kmerseek_git_sha` identify source commit
`7fc717401f1b08f7454641ded436677ac0b9efb8`. Cargo at that commit reports version
`0.6.0`, while the container label is `0.6.0-rc1`.

This RC predates PR 179. It still has the Poisson filtering options and columns;
it does not provide the proposed `--max-evalue` filter. The reducer ranks its
hits by `region_evalue`, with shared k-mers as the tiebreak. Both index and search
explicitly use `--pr-same-from region-length-scaled`. These results must be
labelled RC1, not the eventual final release.

`make prepare-v060 V060_RELEASE=0.6.0-rc1` selects that verified image digest.
The generated job checks version `0.6.0`, the exact source commit, and the
probability-rule option before starting the workflow. An alternative image digest
is refused in RC1 mode. The final-release mode retains its PR 179 interface checks.

Eight regression tests pass, including RC1 digest/source checks and generated
shell syntax. The image has `procps`, no entrypoint, and no Python; only the
kmerseek steps use it. Reference construction and regex controls keep their
separate Python image. The existing restart resource estimates are from old
builds and must be checked against the RC1 pilot before scaling up.

## Submitted cys2 run

The concurrent toxin-status chat submitted the cys2 jobs on 2026-12-16. This chat
verified them and did not submit duplicate jobs:

| Job | Observed state | Purpose |
| --- | --- | --- |
| 56137784 | RUNNING | Cys2 pilot, five k-sizes |
| 56137850 | PENDING, Dependency | Full cys2 rerun after successful pilot |

Launch root: `$SCRATCH/cys-rc1-20261216`. The running launcher uses the existing
Python-containing RC1 image at
`$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img`, rather than
pulling the smaller image pinned by the preparation generator. Its recorded SIF
SHA-256 is `c3f4d8611db6a47adca40de0e6dcf51b6496c47d7e538440529b150ed64abe70`.
The pilot's version log reports `kmerseek 0.6.0`; the Nextflow log confirms
`region-length-scaled` and a separate results directory. The running pipeline has
one probability-rule argument per command, not the duplicate produced during
concurrent edits.

The full-run dependency requires the five pilot hit files to each contain at
least one finite, nonnegative region E-value. This is not a claim that the pilot
or the full run has finished. The six-alphabet RC1 pilot has not been submitted
by this chat.
