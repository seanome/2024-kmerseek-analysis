# One alphabet/k-size grid for every benchmark

All new QFO, SCOPe, Swiss-Prot, time-split, toxin and cysteine comparisons use
`data/kmerseek_benchmark_grid.tsv`: 224 pairs across 24 alphabets. Protein uses k5–8.
The original SCOPe ranges apply to the other general alphabets, with step 2 for
all seven two-letter alphabets. Cys2 uses k12–28 step 2. The previous cysteine experiment's
`cys_hp3` name is an alias of `hp_pbotc_1st_ed_hpc3`; it is not a separate alphabet.

The aim is to test whether cysteine-specific encoding behaves differently. The shared
list includes all alphabets in toxin/cysteine experiments and cys2 in general benchmarks.
No alphabet is omitted because an experiment was originally designed around another one.

`scripts/run_shared_benchmark.py` is the entry point for new matched comparisons.
Its `--kind` accepts qfo, scope, swissprot, time-split, toxins and cysteine. Supply the
workflow main.nf with `--workflow`, a fresh settings directory with `--out`, and pass
ordinary Nextflow options after `--`. Without `--execute`, it only writes native settings,
a pair manifest and command.json. Execution requires a Slurm allocation. First requests
must still be sized from measured history; this utility does not submit or size jobs.

The launcher puts every canonical pair into the workflow's native format and passes
those settings explicitly after other configuration files. It refuses per-experiment
pair filters. Existing QFO and Swiss-Prot launchers also check their generated exports.
Historical launch files and results keep their original settings; use this common entry
point for new comparisons rather than an old Makefile target with a smaller grid.

Cys2 is masked in the QFO, Swiss-Prot, time-split and toxin/cysteine adapters to remove
all-non-cysteine seeds. SCOPe's current workflow has a global mask switch; the shared
adapter enables it for the whole run and retains its measured cys2 resource gate.
Masked cys2 time-split indexes have distinct cache names. Toxin/cysteine adapters use
the per-setting workflow path, because the alphabet-batch path does not honor masks.

Mismatch-penalty metadata comes from SCOPe's settings_per_alphabet.tsv at d18b651c.
Measured values are retained; cys2 has exact and C=2 arms. Time-split uses the supplied
c_opt value, with fixed C=2 where no measured value exists. K-size equality does not
imply equality of masking, extension arms, sampling or score thresholds; record these
alongside the pair manifest. No new benchmark result is claimed.

Validation checks the actual settings files emitted for all six workflow formats,
including equality of all 224 pairs, cys2 masking, and refusal of pair-dropping overrides.
Full Nextflow execution and new-pair resource validation have not been performed.
