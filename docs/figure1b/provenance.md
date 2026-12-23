# Provenance of the former Figure 1b (bits per letter)

Written 2026-12-19 by Claude Code at Olga's request. Sherlock work followed
`/etc/agents/AGENTS.md`, `storage.md`, `slurm.md` and `software.md` as read that day.

## Inputs: reused or downloaded

| Database | Release | Reused or downloaded | Path on Sherlock | Check |
|---|---|---|---|---|
| UniRef100 | 2026_04 | downloaded 2026-12-19, 63,065,088,280 bytes in 1,547 s | `$GROUP_SCRATCH/uniprot/2026_04/uniref/uniref100/uniref100.fasta.gz` | bytes and md5 `923e539321e9bfe6a9b74d343284d600` match `RELEASE.metalink`; metalink unchanged during the download |
| UniRef90 | 2026_04 | downloaded 2026-12-19, 32,692,271,968 bytes in 805 s | `.../uniref90/uniref90.fasta.gz` | md5 `9410e1bb6269000a1b1c332854c75322` matches |
| UniRef50 | 2026_04 | downloaded 2026-12-19, 9,182,717,121 bytes in 241 s | `.../uniref50/uniref50.fasta.gz` | md5 `0dd988dc772143255691f30c0fb9e396` matches |
| Swiss-Prot | 2026_03 | reused: notebook 300's download of 2026-10-21 | copied from `$SCRATCH/peptide-lookup-300/db/` to `$GROUP_SCRATCH/uniprot/2026_03/knowledgebase/` | sha256 `a9c3496a...4169536` matches notebook 300 `db_manifest.tsv` |
| Human `UP000005640_9606` | 2026_03 | reused: notebook 300's download of 2026-10-21 | same folder | sha256 `64299d01...79dce` matches notebook 300 `db_manifest.tsv` |

Notebook 300's UniRef90 (release 2026_03) was not used: Olga asked for the current
UniRef release. No published amino acid table was used (`decision_log.md`). No count was
repeated: none of these files had been counted before except Swiss-Prot 2026_03, whose
count is repeated here on purpose as the check that the new counting route agrees with
notebook 363 (it does, residue for residue).

## Code and software

- Repo scripts: `docs/figure1b/` on branch `olgabot/figure1b-entropy-v7` (cut from
  `origin/main` at `a15cf894`). The Sherlock jobs ran the copies of
  `sherlock/*.sbatch` at commit 7056544. Later commits changed the output folder of
  `download_uniref.sbatch` and the error checks of both job scripts, not how residues are counted.
- Alphabet classes: kmerseek v0.6.0, commit `defb2b072eace01bcb809e4dd525c0acf3de007e` (the tag
  `v0.6.0` is the merge `7adb89a`; `src/` is identical), `src/rust/alphabets.rs`, sha256
  `410ae0732ba92aa31cb586405e17768e47d996261fcfc7b42b0f77cdfe963332`, read with
  `git show` (nothing checked out). Protein20, Dayhoff6 and hp_lehninger2 are encoded by the sourmash
  crate kmerseek pins (0.20.0, from `Cargo.lock` at that commit); Dayhoff6 is read from its
  `src/encodings.rs` `DAYHOFFTABLE`, sha256
  `2ba9e3c845a5a7ab2d7a702727cb9ff75e1efde2c35faf845e8341f83c881bc0`.
- Counting: seqkit v2.14.0 and pigz 2.8 from the conda environment
  `$GROUP_HOME/olgabot/envs/fig1b-seqkit` (explicit lock file:
  `sherlock/fig1b-seqkit.lock.txt`); GNU awk 4.0.2 and GNU sort 8.22 from Sherlock's
  own system.
- Tables and figure: Python 3 in `/Users/olga/anaconda3/envs/2025-kmerseek-analysis`,
  matplotlib 3.10.8, the repo's `notebooks/nature.mplstyle` and `notebooks/pubfig.py`.

## Sherlock jobs (all `--partition=hns,normal`)

| Job | What | State | Elapsed | CPUs | Max memory |
|---|---|---|---|---|---|
| 56442493 | build seqkit environment | completed | 0:00:26 | 2 | - |
| 56442525 | download UniRef50 | completed | 0:04:29 | 2 | - |
| 56442535 | download UniRef90 | completed | 0:14:32 | 2 | - |
| 56442538 | download UniRef100 | completed | 0:27:48 | 2 | - |
| 56443060 | count Swiss-Prot | completed | 0:00:20 | 4 | - |
| 56443150 | count human | completed | 0:00:11 | 4 | - |
| 56443421 | count UniRef50 | completed | 0:09:03 | 8 | 6.5 GB |
| 56443857 | count UniRef90 | completed | 0:29:13 | 8 | 12.9 GB |
| 56444571 | count UniRef100 | completed | 1:03:10 | 8 | 17.4 GB |
| 56443607 | seqkit tests (4 tests, all pass) | completed | 0:00:14 | 2 | - |

Failed jobs and their causes, all fixed before resubmitting:

- 56442494-56442496 (downloads): Sherlock's curl has no `--retry-all-errors`; replaced by
  a retry loop.
- 56442914, 56442915 (Swiss-Prot and human counts): the job's own subset recount caught
  millions of counts for `*` and `-` where the file has neither: the script's unquoted
  loop had turned `*` into file names (decision_log.md, section 3). Those two were taken
  out of the letter list and are counted by a second route.
- 56443464 (tests): a test read a 17-residue file with the function that refuses files
  missing any standard residue; the test now reads it directly. 56443604 was cancelled
  before it ran, to fix the expected length in the same test.

Logs of the ten completed jobs are in `sherlock/logs/`; the failed jobs' logs were not kept in the repo.

## Checks every count passed

- gzip: `pigz -t` on the whole file.
- records: equal to UniProt's official count for all four with one (UniRef100
  227,086,028; UniRef90 125,724,408; UniRef50 41,243,524; Swiss-Prot 575,748). Human
  2026_03 has no official count we could find for that release; its 20,652 records equal
  the 2026_04 README's count of canonical human proteins.
- every header matches the database's pattern; no empty record; no duplicate ID.
- `seqkit stats` record count and total length equal the sums of the per-record counts.
- the 26 letters plus "other" add up to the total length; "other" is fully explained by
  the second-route count of non-letter symbols (it is 0 in all five files).
- the first 20,000 records recounted by `seqkit seq -s | fold -w1 | sort | uniq -c`
  agree letter by letter.
- Swiss-Prot reproduces 209,008,777 standard residues and notebook 363's four entropies.
- in `entropy.py`: every alphabet partitions the 20 residues, class counts add up to the
  standard total, probabilities sum to 1, 0 <= H <= min(log2 n, H of Protein20), and the
  two binary alphabets equal the binary entropy of one fraction.

The results are measured on the final files; nothing here comes from a release candidate
or a sample.
