# kmer_occupancy

Exact counts of how many of the `a^k` possible k-mers of a reduced amino-acid alphabet appear
in a protein database (occupancy), and how many never appear (nullpeptides). One presence bitmap
per k, no hashing or sampling. Windows with a non-standard residue (B, J, O, U, X, Z, `*`, ...)
are skipped and never cross two proteins.

```bash
cd tools/kmer_occupancy
cargo build --release --locked
cargo test --release
./target/release/kmer_occupancy windows --fasta db.fasta.gz --out windows.tsv
./target/release/kmer_occupancy count --fasta db.fasta.gz --alphabet-name hp_lehninger2 \
    --classes "AFGILMPVWY CDEHKNQRST" --windows windows.tsv --out count.tsv
./target/release/kmer_occupancy expected --shares "0.53 0.47" --k 20 --n-windows 198215765
```

The last line is the random-letters model for Swiss-Prot 2026_04 at k = 20: the share of residues in each
of the two letters, and n_windows at that same k, which is in
`results/kmer_occupancy/raw/swissprot/windows.tsv`.

If a change to the counter can alter a count, raise `COUNTING_VERSION` in `src/lib.rs`. The
driver then makes `windows.tsv` and the counts again, and the merge refuses counts made under the old rules.

- Driver for one database, all 24 alphabets (`alphabets_24.tsv`): `scripts/kmer_occupancy_run.py`
- Tables and checks: `scripts/kmer_occupancy_merge.py`; figures: `scripts/kmer_occupancy_figures.py`;
  report and captions: `scripts/kmer_occupancy_report.py`
- A second count of the missing k-mers, with numpy: `scripts/kmer_occupancy_check_nullpeptides.py`
- What a new release changed: `scripts/kmer_occupancy_change.py`
- UniRef on Sherlock (Stanford's computing cluster): `scripts/kmer_occupancy_sherlock.py plan|submit` with the jobs in `sherlock/`
- Results: `results/kmer_occupancy/REPORT.md`

## Counting a new release

Count all five databases on the new release before merging: the merge stops when their release
labels differ. Run every command from the repository root.

### 1. Human and Swiss-Prot

Download the two files from https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/:
`complete/uniprot_sprot.fasta.gz`, whose md5 (a checksum, to see that the download is complete) is in
`complete/RELEASE.metalink`, and `reference_proteomes/Eukaryota/UP000005640/UP000005640_9606.fasta.gz`.
The release is the `<version>` in `RELEASE.metalink`. Nothing checks the label you type against the
file, so copy it from there:

```bash
RELEASE=$(sed -n 's:.*<version>\(.*\)</version>.*:\1:p' RELEASE.metalink | head -1) && echo "$RELEASE" &&
python scripts/kmer_occupancy_run.py --database human --release "$RELEASE" --fasta UP000005640_9606.fasta.gz --outdir new_raw --threads 16 &&
python scripts/kmer_occupancy_run.py --database swissprot --release "$RELEASE" --fasta uniprot_sprot.fasta.gz --outdir new_raw --threads 16
```

Sherlock job 56836062 ran the two counts for release 2026_04, on 16 cores with 32 GB. Replace
`human` and `swissprot` in `results/kmer_occupancy/raw/` with the folders in `new_raw/`, and give each
a `download_record.tsv` like the present one. The Sherlock checkout needs them too: `submit` in the
next step stops when its Human and Swiss-Prot are on another release.

### 2. UniRef

Set the new release in `scripts/kmer_occupancy_sherlock.py` (`RELEASE`, `RESIDUES`) and in
`sherlock/fetch_uniref.sbatch` (`RELEASE`, the three md5s), and move the old `~/kmer_occupancy/raw/uniref*`
folders on Sherlock away. Then, on Sherlock, run `python3 scripts/kmer_occupancy_sherlock.py submit` and
wait until the `occ-merge` job has finished. The jobs write to `~/kmer_occupancy/`, and the report reads
only this repository.

The three UniRef folders counted on Sherlock in December 2026 have no `alphabets.tsv`, the record of
the residue groups. Without it `submit` stops, and so does the merge after this copy. Before either,
run this once on Sherlock, from the repository root:

```bash
for level in uniref50 uniref90 uniref100; do /bin/cp tools/kmer_occupancy/alphabets_24.tsv ~/kmer_occupancy/raw/$level/alphabets.tsv; done
```

### 3. Change what is typed in

- `scripts/kmer_occupancy_merge.py`: `C7_RELEASE` and `C7_SOURCE`. Make that new Swiss-Prot reference
  table in `results/kmer_occupancy/reference/` with the seqkit command beside them: a first line
  `residue,count`, then one line per amino acid.
- `scripts/kmer_occupancy_run.py`: `C2_FASTA`.

`tests/test_kmer_occupancy.py` fails while `C7_RELEASE` or `C7_SOURCE` is out of date. No test notices an
out-of-date `C2_FASTA`.

### 4. Copy the counts back and merge

On the laptop, as one command that can be run again until the new tables are committed, because it reads
the last release's tables from the last commit. A step that fails stops the ones after it. `--delete` removes files
from the copied `uniref*` folders that Sherlock does not have, so old and new counts are never mixed.
`sherlock-dtn` is an alias in `~/.ssh/config`. Put the paths of the two downloaded files after `human=`
and `swissprot=`.

```bash
cargo build --release --locked --manifest-path tools/kmer_occupancy/Cargo.toml &&
pixi exec rsync -av --delete --exclude '*.partial' 'sherlock-dtn:/home/users/olgabot/kmer_occupancy/raw/uniref*' results/kmer_occupancy/raw/ &&
python scripts/kmer_occupancy_merge.py &&
mkdir -p old_tables &&
git show HEAD:results/kmer_occupancy/kmer_occupancy.tsv > old_tables/kmer_occupancy.tsv &&
git show HEAD:results/kmer_occupancy/kmer_occupancy_summary.tsv > old_tables/kmer_occupancy_summary.tsv &&
python scripts/kmer_occupancy_change.py --old old_tables &&
python scripts/kmer_occupancy_check_nullpeptides.py --fasta human=UP000005640_9606.fasta.gz swissprot=uniprot_sprot.fasta.gz &&
python scripts/kmer_occupancy_figures.py &&
python scripts/shrink_png.py figures/kmer_occupancy_*.png &&
python scripts/kmer_occupancy_report.py
```

If `kmer_occupancy_change.py` stops because `old_tables/` has old column names, run the commands it prints, then
this command from `python scripts/kmer_occupancy_change.py` on: the `git show` lines would bring the old names
back.

The report also has typed-in facts about the counts of steps 1 and 2 and the tables made here. Correct them in
`scripts/kmer_occupancy_report.py`, then run that script again: `RUN_LOG` and the jobs named under "Run
details"; `COMPARED` and `COMPARED_FASTA`, after comparing by hand again. Delete an entry that no longer
holds. `tests/test_kmer_occupancy.py` fails while a checksum there is out of date. It does not read the job,
date and commit typed beside them.

### 5. Update the paper's figure

Change by hand, in the legends `docs/figure1/SuppFig1_caption.md` and
`figures/suppfig1_24_alphabets_l_caption.md`:

- the release of the k-mer counts, and in the first legend the number of Swiss-Prot residues in it, the sum of
  `results/kmer_occupancy/residue_counts_swissprot.tsv`;
- where the counts are from: "(PR 271; human and Swiss-Prot recounted on release 2026_04 in PR 284)". Replace all
  of it, for example with "(PR 271; all databases recounted on release 2027_01 in PR 300)", because UniRef50 is
  then recounted too. No test reads this.

If `k_first_nullpeptide` (the first k with a nullpeptide) or `k_half_occupancy` (the first k where under
half of the possible k-mers appear) changed in Human, Swiss-Prot or UniRef50, which section 6 of `REPORT.md`
says (`kmer_occupancy_report.py` prints which databases it leaves out), also:

- copy the new values to `tables/suppfig1_kmer_occupancy.tsv`, and to
  `tables/ksizes_to_test_24_alphabets.tsv`: `k_min` is Human's `k_first_nullpeptide`, `k_max` is
  UniRef50's `k_half_occupancy`, and `n_ksizes` is `k_max` - `k_min` + 1;
- correct the k values in the first legend, and the counts made from them: the settings (an alphabet with one k
  and one mismatch penalty) that use a k outside the k-sizes to test, and in the second legend the pairs of
  alphabet and k;
- check the second legend's sentence that begins "In every alphabet";
- check `figures/sf3cd_notes.md`, which says for which alphabets these k-sizes agree with those of an older
  rule. No test reads it.

Then draw Supplementary Fig. 1d and panel l of the older figure (`figures/SuppFig1.pdf`, which is not in the
paper), and join the pages. Use the 2025-kmerseek-analysis environment, because the drawing needs matplotlib
3.10 or later. Inkscape, and pdfunite from poppler, must also be installed:

```bash
python scripts/plot_suppfig1_24.py --sf1 &&
python scripts/plot_suppfig1_l.py &&
python scripts/assemble_suppfig1_suppfig2.py &&
python scripts/assemble_suppfig1.py
```

`tests/test_suppfig_legends.py` fails while one of these is out of date, except where this step says that
no test reads it. No test reads `figures/suppfig1_acd.pdf` and `figures/suppfig1_acd.png`: commit them together
with the SVG. The last command writes
`figures/SuppFig1_caption.md` from the legends of the older figure's panels, which do not include
`docs/figure1/SuppFig1_caption.md`. Leave `figures/suppfig1_24_alphabets_caption.md` as it is: panel c keeps
the k values it was drawn with, because no script draws that design now. They are those of release 2026_04.
