#!/usr/bin/env nextflow
nextflow.enable.dsl=2

/*
 * Containers are pinned by DIGEST, not tag. The foldseek pin previously used a bioconda
 * tag that was retagged upstream, and the run died on Sherlock with "manifest unknown"
 * -- the standard symptom. Digests are immutable, so a reviewer re-running this in six
 * months gets the same image. Human-readable versions, for Methods:
 *   foldseek 10.941cd33  hmmer 3.4   mmseqs2 18.8cc5c   hhsuite 3.3.0
 *
 * foldseek moved 9 -> 10 for one reason: 9.427df8a has no --gpu flag at all, so the
 * ProstT5 arm could only ever run on CPU. Both foldseek arms move together rather than
 * pinning two versions, so foldseekSearch results from before this change are not
 * comparable to results after it -- rerun that arm rather than mixing them.
 * Resolve a new digest with:
 *   curl -s 'https://quay.io/api/v1/repository/biocontainers/<tool>/tag/?specificTag=<tag>'
 */

/*
 * qfo-pfam-region-benchmark
 *
 * Domain finding, not orthology.
 *
 * Every tool here searches human query proteins against a QfO target proteome and
 * reports aligned regions. Each reported region is turned into a *domain call* by
 * transferring the Pfam domains annotated on the overlapped target interval onto the
 * query interval. The call is then scored against the query protein's own Pfam domain
 * instances: right family, right place. A tool that recovers the correct protein but
 * puts the region in the wrong place scores no better than a miss.
 *
 * This is deliberately not the pair-level ROC used by ../pfam-benchmark-tools and
 * ../qfo-pfam-benchmark. Those ask "is this human protein homologous to that species
 * protein". This asks "which stretch of this human protein is a PF00001, and did the
 * tool find it".
 *
 * Tools compared:
 *   kmerseek       region-scoped Poisson scoring, full alphabet x ksize matrix
 *   hmmer3-phmmer  single-sequence HMM search
 *   hmmer3-jackhmmer   3 iterations (params.jackhmmer_iterations)
 *   mmseqs2-seqseq / mmseqs2-iterative
 *   hhblits        profile-profile
 *   foldseek       structure-structure (AlphaFold models)
 *   hmmscan        query vs Pfam-A directly -- not a competitor, the reference ceiling
 *                  for what direct annotation achieves without any target proteome
 *
 * Runs on Stanford Sherlock (SLURM + Apptainer). See README-sherlock.md and Makefile.
 */

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------
def home = System.getProperty('user.home')

params.qfo_dir       = "${home}/data/quest-for-orthologs/QfO_release_2020_04_with_updated_UP000008143"
params.annotations   = "${projectDir}/../../results/pfam_benchmark/annotations"
params.outdir        = "${home}/data/qfo-pfam-region-benchmark/results"
params.structures    = "${home}/data/alphafold_structures"

// Pfam-A.hmm for the hmmscan annotation ceiling. Skipped when absent.
params.pfam_hmm      = "${home}/data/pfam/Pfam-A.hmm"

// --- query-protein covariates ---------------------------------------------
// Results are cut by HGNC gene group, dN/dS, pLDDT and disorder, the same axes the
// 200-series notebooks stratify on. Each is optional; a missing file drops that axis
// and leaves the rest working.
params.hgnc_file  = "${home}/data/gencode/results-human-mouse-orthologs/hgnc_complete_set.txt"
params.omega_file = "${projectDir}/../human-mouse-dnds-omega/results/omega_results.tsv"
params.mobidb_cache = null   // optional curated disorder; pLDDT<50 proxy is always computed
// Sequence-based disorder, on by default: it costs one short CPU task over the query FASTA
// and gives an axis that does not share pLDDT's MSA-depth confound.
params.skip_metapredict = false
params.metapredict_threshold = null   // null means metapredict's own default

// Second, function-anchored truth set. Pfam-A domains are DEFINED by profile HMMs and
// phmmer/jackhmmer/hhblits are profile methods, so Pfam truth is circular with those
// baselines -- and worse, a region Pfam never annotated is labelled absent, so every
// correct cryptic-domain rescue scores as a false positive. Swiss-Prot FT features are
// literature-curated and defined by function, circular with neither the profile baselines
// nor the structure baselines. Set to null to run the Pfam arm alone.
params.swissprot_dat = "${home}/data/uniprot/uniprot_sprot.dat.gz"

// Pfam-N: the explicit "Pfam-A HMMs missed these" label set, and the only truth set here
// that is not circular with the profile baselines -- it exists where those HMMs
// failed. The gray-zone convention stops the benchmark charging for calls in Pfam-silent
// territory; this is what turns a slice of them back into scoreable true positives.
//
// Built ahead of the run rather than inside it: the source is ~17.4 GB streamed from EBI
// and compute nodes here have no outbound internet. `make pfamn-truth` writes this dir.
params.pfamn_dir = null

// M-CSA catalytic residues: function defined by mechanism, curated from the literature,
// circular with neither the profile HMMs nor any fold classification. Coverage is small
// (95 human proteins, 0.5% of the query set), so it is a VIGNETTE like the MHC block --
// do not let it carry a headline number. Built by `make mcsa-truth`.
params.mcsa_dir = null

// Held-out evaluation. Nothing here learns from the data, so there is no model to
// overfit -- but picking the best of 113 alphabet x ksize combos on the same instances
// you report IS selection, and reporting the winner on the data that chose it is
// optimistically biased. Grouped by Pfam family so a family cannot appear on both sides.
params.split_by         = "family"
params.holdout_fraction = 0.5
params.split_seed       = 20260818

// Strict "correctly parsed" criterion used by structure-based domain parsers, reported
// alongside the looser params.min_overlap.
params.strict_iou = 0.8

// HHblits background database (UniRef30). Without it hhblits runs single-sequence
// profiles and lands near phmmer -- see README-sherlock.md for the download.
params.hhblits_db    = null
// Leave the HHblits arm out entirely. It is the most expensive sequence arm (555 CPU-hours
// over nine targets on run-midi-plus) and not every benchmark compares against it; the
// DisProt run (notebook 251) does not.
params.skip_hhblits = false

// --- kmerseek alphabet x ksize matrix -------------------------------------
// Same alphabet set as the kmer-spectra pipeline. HP floor is 18, not 15: a 2-letter
// alphabet at k=15 has 32768 possible k-mers against ~20k x 20k proteins, and the
// measured output volume at k=18 was already 838 MB compressed for the *smallest*
// species. k=15-17 is a separate, deliberate experiment, not part of this sweep.
// Scope a run down without editing the matrix, for smoke tests on a mini set.
//   --target_species     comma-separated TARGET labels, e.g. "yeast,ecoli"
//   --kmerseek_encodings comma-separated alphabet names, e.g. "gbmr4,wwmj5"
//   --kmerseek_combos    comma-separated encoding:ksize, e.g. "protein20:10,gbmr4:14"
// All three default to null, meaning the full sweep.
//
// --kmerseek_encodings and --kmerseek_combos differ in what they keep. Naming encodings
// keeps each one's entropy-derived kmin..kmax from the matrix below, so a run scoped to a
// couple of alphabets still sweeps them over the same ksize range the full sweep would
// have used. Naming combos replaces the matrix outright, ksizes included, and is for
// picking out individual cells. Combos wins if both are given.
//
// The reason to have the encoding-level flag at all: an alphabet's ksize range is derived
// from its measured bits/symbol, and that derivation belongs in one place. A Makefile
// target that spelled out twenty encoding:ksize pairs would be a second copy of the
// entropy table, and a copy that nothing checks against the original.
//
// Human is always the query and never appears in the species list. Every search is human
// against one target proteome, so --target_species yeast,ecoli means two searches:
// human_vs_yeast and human_vs_ecoli. The old --species spelling still works.
params.target_species     = null
params.species            = null
params.kmerseek_encodings = null
// Sweep EXTRA_ENCODINGS as well as the default matrix. Off by default for the reason the
// EXTRA_ENCODINGS comment gives at length: a bare `nextflow run` must keep expanding to
// exactly ALL_ENCODINGS, or an in-flight sweep silently widens by 40 combos on its next
// -resume and every one of them dies under an older image. Turning this on is a statement
// that the image being passed HAS the alphabets, which is why run-midi sets it in the same
// breath as --kmerseek_image.
params.kmerseek_extra_encodings = false
// The image the EXTRA_ENCODINGS alphabets run under, when they differ from the rest of the
// sweep. Per TASK, not per run: it reaches only the kmerseek index and search tasks whose
// alphabet is one of those two, so params.kmerseek_image -- which is also the container for
// every python-labelled process, truth building and scoring included -- keeps its value and
// its cache. Unset means one image for everything, which is what a run whose kmerseek build
// already has the alphabets wants.
params.kmerseek_extra_image = null
params.kmerseek_combos    = null
// Sweep only the (target, combo) cells whose search result is already in the store, and
// launch no new search. For finishing a run whose remaining searches are the ones that
// cannot finish. On 2026-09-11 run-midi-plus had every arm scored except 16 gbmr7 k9-k11
// searches that were OOM-killed at 96, 192 and 288 GB and then ignored, and a plain
// -resume would have run all sixteen through the same three attempts, about three hours
// each, before ignoring them again and letting the report build. An ignored search leaves
// the store empty on purpose (see kmerseekSearch), so "not in the store" is exactly "did
// not finish", and this says so without naming cells.
//
// Per cell, not per combo: yeast, ecoli and ciona finished gbmr7 ksizes the larger
// proteomes could not, and those results stay in the sweep. The per-arm counts are taken
// from the same filtered list, so a scoring group closes on the cells that will arrive
// rather than waiting for the whole search channel to end.
//
// An error when the store holds nothing, because on a fresh --outdir this would otherwise
// sweep nothing and build a report over it.
params.kmerseek_stored_only = false

// Two-letter partitions that are not kmerseek alphabets, for notebook 246 (experiment A:
// is the H/P result about hydrophobicity or about any 2-letter alphabet). Read only by
// `-entry randomAlphabets`; the main workflow ignores every param in this block.
//
// One or more manifest TSVs, comma-separated ('#' lines skipped), with columns name,
// partition_tsv and optionally alphabet. partition_tsv is a residue/class file next to
// the manifest (see bin/encode_partition.py) or '-' for a kmerseek alphabet used as is.
// With a partition, query and target FASTAs are rewritten class 1 -> A, class 2 -> D and
// searched as protein20, which is the same exact k-mer match a built-in 2-letter alphabet
// with that partition makes. The name is the arm's label in every file name:
//   human_vs_<species>.<name>.k<k>.lcfalse.extend-c<C>.regions.parquet
// Mask off only: kmerseek's low-complexity mask would be computed on the A/D string,
// which is not what it computes for a built-in alphabet.
//
// kmerseek 0.4 only. Every search extends its exact k-mer runs through mismatches at
// each penalty C, chains runs on nearby diagonals, and reports region_evalue from a
// Karlin-Altschul fit stored in the index, one fit per C. The same settings as the
// invertebrate dark set: X-drop 4 x C, chains up to 30 residues apart and 10 off the
// diagonal, 500 fit queries. One C for every arm, so the arms differ only in partition.
params.extra_encoded_alphabets        = null
params.extra_encoded_ksizes           = '19'
params.extra_encoded_penalties        = '1.63,2'
params.extra_encoded_xdrop_per_penalty = 4
params.extra_encoded_chain_max_gap    = 30
params.extra_encoded_chain_max_shift  = 10
params.extra_encoded_ka_queries       = 500

// Low-complexity k-mer removal. Swept as a toggle when it was an open question -- every
// alphabet and ksize with and without it, which doubled the search count -- and now fixed
// OFF, because the sweep answered it: dropping low-complexity k-mers did not move the
// metrics enough to pay for a second arm of every combo.
//
// `lc` is in the storeDir entry name (<label>.<alphabet>.k<k>.lc<lc>.kmerseek.rocksdb and
// human_vs_<label>...lc<lc>.regions.parquet), so narrowing this list drops the lctrue
// tasks and leaves every cached lcfalse index and search hitting exactly as before. Put
// `true` back to measure it again:
//   --low_complexity_toggle false,true
params.low_complexity_toggle = [false]

// On the command line a list arrives as the string "false,true", and .collect on a String
// iterates its characters -- so the documented override would have silently produced ten
// one-character "settings" rather than two booleans.
def LC_TOGGLE = (params.low_complexity_toggle instanceof List
                 ? params.low_complexity_toggle
                 : params.low_complexity_toggle.toString().tokenize(','))
    .collect { it.toString().trim().toLowerCase() }
    .collect { v ->
        if (!(v in ['true', 'false'])) {
            error "--low_complexity_toggle takes true and/or false, not '${v}'"
        }
        v == 'true'
    }
    .unique()
if (LC_TOGGLE.isEmpty()) {
    error "--low_complexity_toggle is empty; it needs at least one of true, false"
}

// [cli_flag, label, kmin, kmax]. In kmerseek v0.4.0 the CLI name and the moltype written
// into the CSV are the same string, so one column serves both.
//
// Every alphabet was renamed in PR #43 to state its class count: protein is protein20,
// dayhoff is dayhoff6, hp_lehninger is hp_lehninger2, hp_lehninger_plus_c is
// hp_lehninger_c_nonpolar2, hp_shuffled_control is hp_random_control2. Results produced
// under the old names will not join these labels.
//
// Twelve ksizes for the HP family, ten for everything else, from a bit-matched floor. The
// HP alphabets get the wider range because they are what the paper is testing and the k
// optimum is least constrained there.
//
// The floor uses real entropy, not log2(classes). log2(n) assumes every class is equally
// likely, which overstates every coarse alphabet. The bits/symbol below come from
// amino-acid background frequencies grouped as kmerseek groups them
// (notebooks/ortholog_analysis_utils.entropy_per_symbol). HP carries 0.994 bits/symbol, so
// its k18 floor is 17.9 bits, and every kmin is round(17.9 / bits). Below that floor a
// coarse alphabet produces prohibitive output volume.
//
// Two entries contradict class count, which is why entropy is measured rather than
// assumed. hp_lehninger_hpc3 has three classes but 1.128 bits/symbol against HP's 0.994,
// because cysteine is ~1.4% of residues. gbmr7 carries less information than wwmj5, 1.976
// against 2.197, despite two more classes, because its classes are unbalanced.
def ALL_ENCODINGS = [
    // k=4 dropped: 20^4 = 160_000 keys against ~11.3M proteome k-mers means the entire
    // keyspace is occupied ~70 times over, so every query 4-mer matches a large share of
    // the proteome. It OOM-killed its task and the result would be noise either way.
    ['protein20', 'protein20', 5, 13],                      // 4.176 bits/sym, 9 ksizes
    ['uniprot18', 'uniprot18', 5, 14],                      // 3.951 bits/sym, 10 ksizes
    ['hsdm17', 'hsdm17', 5, 14],                            // 3.742 bits/sym, 10 ksizes
    ['wass14', 'wass14', 5, 14],                            // 3.626 bits/sym, 10 ksizes
    ['mmseqs12', 'mmseqs12', 5, 14],                        // 3.293 bits/sym, 10 ksizes
    ['sdm12', 'sdm12', 6, 15],                              // 3.127 bits/sym, 10 ksizes
    ['dayhoff6', 'dayhoff6', 8, 17],                        // 2.278 bits/sym, 10 ksizes
    ['wwmj5', 'wwmj5', 8, 17],                              // 2.197 bits/sym, 10 ksizes
    ['gbmr7', 'gbmr7', 9, 18],                              // 1.976 bits/sym, 10 ksizes
    ['gbmr4', 'gbmr4', 12, 21],                             // 1.522 bits/sym, 10 ksizes
    ['hp_lehninger_hpc3', 'hp_lehninger_hpc3', 16, 27],     // 1.128 bits/sym, 12 ksizes
    ['hp_lehninger2', 'hp_lehninger2', 18, 29],             // 1.000 bits/sym, 12 ksizes
    ['hp_lehninger_c_nonpolar2', 'hp_lehninger_c_nonpolar2', 18, 29],// 0.999 bits/sym, 12 ksizes
    ['hp_pbotc_1st_ed2', 'hp_pbotc_1st_ed2', 18, 29],       // 0.994 bits/sym, 12 ksizes
    ['hp_thomas_dill2', 'hp_thomas_dill2', 19, 30],         // 0.966 bits/sym, 12 ksizes
    ['hp_thomas_dill_no_c2', 'hp_thomas_dill_no_c2', 19, 30],// 0.951 bits/sym, 12 ksizes
    ['hp_kyte_doolittle2', 'hp_kyte_doolittle2', 19, 30],   // 0.937 bits/sym, 12 ksizes
]

// Alphabets that exist in kmerseek but are deliberately NOT in the default sweep.
//
// polarity4 and funcgroups8 arrived in kmerseek dd630a8 (2026-08-25), from Rannon &
// Burstein (2026), which credits funcgroups8 to Jain, Jain & Jain (2014) and polarity4 to
// Ball, Hill & Scott (2014). The sweep that is running was built from 3fdfd51a
// (2026-08-24) and its binary does not have them, so they need a newer image.
//
// They are here rather than in ALL_ENCODINGS because ALL_ENCODINGS is what a bare
// `nextflow run` expands, and the in-flight sweep resumes against it. Adding two rows
// there would silently widen that sweep's matrix by 40 combos the moment anyone
// `-resume`d it, and every one of those tasks would run under the OLD image and die on an
// unrecognised --polarity4 flag. Splitting the list means the default matrix is byte-for-
// byte what it was, so no cached index or search rehashes, and the new alphabets are
// reachable only by asking for them: --kmerseek_encodings polarity4,funcgroups8.
//
// Both ksize ranges come from the same measurement as every row above -- amino-acid
// background frequencies grouped as kmerseek groups them, kmin = round(17.9 / bits) --
// and both are cases where class count would have given the wrong answer:
//
//   polarity4   GAVLIFWMP / STCYNQ / DE / HKR         1.787 bits/sym, not log2(4) = 2.0
//   funcgroups8 GVALI / ST / CM / FY / WHP / NQ / DE / KR
//                                                     2.727 bits/sym, not log2(8) = 3.0
//
// polarity4 carries 1.787 against gbmr4's 1.522 at the same four classes, because it puts
// its split on charge with G and P folded into the hydrophobic class, where gbmr4 keeps G
// and P each alone and so spends two of its four classes on 12.7% of residues. That 0.265
// bits/symbol is the difference between k=10 and k=12 at the floor.
//
// funcgroups8 lands ABOVE dayhoff6 (2.278) and gbmr7 (1.976), which is what eight
// reasonably balanced classes buys, and its 6.56 rounds up to 7 rather than down to 6:
// k=6 would be 16.4 bits, under the 17.9-bit floor, which is the regime that OOM-killed
// protein20 at k=4.
def EXTRA_ENCODINGS = [
    ['cys2', 'cys2', 12, 28],
    ['massspec18', 'massspec18', 5, 9],
    ['aro_hyd_arg_chg_pol5', 'aro_hyd_arg_chg_pol5', 10, 17],
    ['aro_hyd_chg_pol4', 'aro_hyd_chg_pol4', 10, 18],
    ['hp_pbotc_1st_ed_hpc3', 'hp_pbotc_1st_ed_hpc3', 17, 31],
    ['polarity4', 'polarity4', 10, 19],                     // 1.787 bits/sym, 10 ksizes
    ['funcgroups8', 'funcgroups8', 7, 16],                  // 2.727 bits/sym, 10 ksizes
]

// What --kmerseek_encodings and --kmerseek_combos are allowed to name. The default matrix
// stays ALL_ENCODINGS; this is only the lookup table.
def KNOWN_ENCODINGS = ALL_ENCODINGS + EXTRA_ENCODINGS

// The LABEL, not the CLI flag, is what goes into the kmerseekIndex storeDir entry name.
// Two rows sharing a label would therefore name one store entry from two different
// encodings: both tasks build, and the second one's unstage dies with
//   mv: cannot move '<entry>' to '<store>/./<entry>': Directory not empty
// because a directory cannot be moved onto a non-empty directory of the same name.
// Nextflow decides "already in the store" once, when it CREATES the task, and never looks
// again -- not before the move, and not on a retry -- so nothing downstream catches this.
// Checked here rather than trusted, since the two columns are identical today and the
// coupling between them is invisible at the point where a new alphabet gets added.
//
// Over the UNION, not ALL_ENCODINGS alone. An out-of-sweep alphabet reusing an in-sweep
// label is the worse version of this bug: both lists index into the same shared
// kmerseek_index store, so the collision would only surface once someone ran the two
// alphabets against the same species, which could be weeks apart.
def dupEncodingLabels = KNOWN_ENCODINGS*.get(1).countBy { it }.findAll { _l, n -> n > 1 }*.key
if (dupEncodingLabels) {
    error "Repeated encoding labels: ${dupEncodingLabels.join(', ')}. " +
          "Labels name the kmerseek index store entries and have to be unique across " +
          "ALL_ENCODINGS and EXTRA_ENCODINGS together."
}

// kmerseek search filters. min_region_score is the region-scoped cutoff: -log10 of the
// region's Poisson tail, so 1.3 ~ p=0.05 and 3.16 ~ p=0.0007. It is OR'd with
// max_query_pvalue, so a strong sub-protein domain hit survives a weak whole-query
// p-value -- which is the entire point of region scoring for domain finding.
params.threshold        = 0.0
params.min_shared_kmers = 2
params.max_query_pvalue = 0.05
params.min_region_score = 1.3

// --- ungapped extension, kmerseek 0.4 only ---------------------------------
// Off by default, and every index and search name is unchanged while it is off.
//
// On, each exact run of shared k-mers is grown outward through mismatches (+1 per agreeing
// encoded position, -C per disagreeing one, stop X below the best), with no gaps and no
// chaining of runs, and each region gets a Karlin-Altschul E-value (`region_evalue`,
// `region_ka_bits`). Without extension kmerseek 0.4 writes region_evalue as inf on every
// row, so this is what makes an E-value ranking possible at all.
//
// C is the alphabet's own optimum, from its measured copy rate kappa in
// assets/kappa_by_alphabet.pfam_a_38.2_seed_pairs_20-30pct_identity.tsv (analysis notebook 230; copied from the invertebrate
// dark-set pipeline, which introduced it): C = -ln(1 - kappa) / ln(1 + kappa x classes -
// kappa). 1.59 for hp_pbotc_1st_ed2, 0.14 for protein20. X = xdrop_per_penalty x C. An
// alphabet with no measured kappa (funcgroups8) gets params.kmerseek_unmeasured_penalty as
// its C; while that is unset ('', the default) it keeps exact regions and the plan log says so.
//
// The E-value's lambda and K are fitted when the index is built, on --kmerseek_ka_queries
// of the target's own sequences, and stored in the index. Such an index is not the index an
// unextended run builds, so its name includes C, X-drop, fit query count and image reference:
// two fits cannot share an entry merely because their penalties match. Searches pass
// --ka-queries 0, so a search
// against an index whose fit was refused fails loudly instead of refitting.
params.kmerseek_extend = false
// kmerseek 0.5.0 fits a Karlin-Altschul line at penalty 2 whenever it builds an index, and a
// search with no penalty flag then extends at that penalty. So under 0.5.0 a run with
// kmerseek_extend off is not exact unless the index is told --ka-queries 0 and the search
// --extend-mismatch-penalty 0. Builds before 0.4 do not know either flag, so this is off
// unless a run target for a 0.5 image turns it on. It adds nothing to a command when off.
params.kmerseek_exact_flags = false
// How kmerseek 0.6.0 counts Pr(same), the chance two positions fall in the same class, for its
// E-values (--pr-same-from; region-length-scaled is kmerseek's default). Passed to every
// kmerseek index, calibrate and search call. '' passes no flag: images before 0.6.0 lack it.
// The index name does not carry the rule, so a 0.6 run needs its own --kmerseek_index_cache
// (the Makefile's run-midi-plus-0.6 uses kmerseek_index_0.6).
params.pr_same_from = ''
def prSameFlag() { params.pr_same_from ? "--pr-same-from ${params.pr_same_from}" : '' }
params.kmerseek_extend_xdrop_per_penalty = 4
params.kmerseek_ka_queries = 500
// More fit queries for a large keyspace: 500 up to 30 bits per seed, doubling every 3 bits
// above it, capped at 3_000 (the dark-set pipeline's rule, kept identical).
params.kmerseek_ka_queries_bits_base = 30
params.kmerseek_ka_queries_bits_per_doubling = 3
params.kmerseek_ka_queries_max = 3000

// --- baseline tool settings ------------------------------------------------
params.mmseqs2_sensitivity = 7
params.mmseqs2_iterations  = 3
params.jackhmmer_iterations = 3

// Walltime for phmmer and jackhmmer, from what they measured, so the first attempt is long
// enough. Runtime is proportional to the target proteome's size and to the number of human
// queries: hours = rate x target FASTA MB x queries / 1_000, times the headroom, at the
// 8 cores the Sherlock profile gives them. The rates are the largest measured on the ELM
// cover runs of 2026-09-25 to -30 (1_303 queries, 8 targets each): jackhmmer 0.41-0.69,
// phmmer 0.14-0.33 hours per MB per 1_000 queries. Added 2026-09-30, after jackhmmer on
// zebrafish (17.6 MB) hit the flat 12 h limit at 11 h 59 min and had to run again; this
// rule gives it 24 h (predicted 13-16 h). The Sherlock profile reads task.ext.hours.
params.hmmer_hours_per_mb_per_1k_queries = 'phmmer:0.33,jackhmmer:0.69'
params.hmmer_time_headroom               = 1.5
params.evalue_report       = 10.0
// Extra flags for opening the sequence tools' own filters, empty by default. The
// matched-permissive setting (nextflow-runs/invertebrate-dark-set/MATCHED-PERMISSIVE.md on
// the dark-set branch) is `--hmmer_extra_flags '--max --domE 1000'` with
// `--evalue_report 1000`, and `--mmseqs2_extra_flags '--min-ungapped-score 0 --mask 0'` with
// `--mmseqs2_sensitivity 7.5`; every tool is then compared at list length 1000 in scoring.
params.hmmer_extra_flags   = ''
params.mmseqs2_extra_flags = ''

// --- domain-call scoring ---------------------------------------------------
// A transferred call counts as hitting a true domain instance when the two intervals
// reciprocally overlap by at least this fraction. 0.5 is the usual domain-boundary
// convention; the eval also emits the full IoU distribution so this can be re-cut
// downstream without re-running the sweep.
params.min_overlap = 0.5

// Where a transferred target domain lands on the query (evaluate_domain_calls.py
// transfer_domains). Which target domains are kept is the same in both modes.
//   projected  the default since 2026-11-10. Each domain is moved by the alignment's
//              offset (qstart - tstart) and cut to the aligned stretch. A 140-residue
//              MMseqs2 alignment over six zinc fingers becomes six finger-sized calls
//              instead of six 140-residue calls, which each failed IoU >= 0.5 against
//              one 23-residue finger (reports/qfo-requested-settings-2026-11-08, PR 216).
//   span       every kept domain gets the alignment's whole query stretch. Every result
//              before 2026-11-10 was scored this way; pass --transfer_mode span to
//              reproduce one.
params.transfer_mode = 'projected'

// A subfolder of --outdir for scoreDomainCalls and everything that summarises its output
// (aggregateMetrics, the MultiQC report). Empty by default: they publish into --outdir
// itself. Set it to rescore an existing run in its own launch folder and outdir, so the
// searches come from cache and the scores already there are not overwritten
// (make rescore-midi-plus-projected sets transfer-projected). For `-entry report` on such
// a run, point --outdir at the subfolder and leave this empty.
params.scoring_subdir = ''

def scoringOutdir = { ->
    params.scoring_subdir ? "${params.outdir}/${params.scoring_subdir}" : "${params.outdir}"
}

// --- MultiQC report --------------------------------------------------------
// One HTML for the whole run: accuracy, the alphabet x ksize sweep, and the trace's
// time/CPU/memory, in the sections built by bin/build_multiqc_inputs.py.
//
// The frontier and the curve sections need ONE truth set, since a number averaged across
// Pfam and Swiss-Prot has no interpretation. Default is Pfam when present (since
// 2026-09-19; Swiss-Prot before that): every proteome carries a full Pfam map, whereas
// Swiss-Prot coverage follows curation depth and ranks Ciona by its 23 reviewed proteins.
// Pfam's circularity with the profile baselines is measured by the hmmscan ceiling.
params.skip_multiqc = false
params.multiqc_primary_truth = null
params.multiqc_config = "${projectDir}/assets/multiqc_config.yaml"
// Rows per grouped plot and curves per PR/ROC plot, ranked by Fmax. The sweep is 113
// alphabet x ksize combos x 2 low-complexity arms; plotting all of them against ten
// baselines would bury the baselines, so each baseline contributes its one variant and
// the sweep contributes its best few. Several rather than one on purpose: whether the
// winning combo is a lone spike or the top of a plateau of near-identical combos changes
// what the result means, and one point cannot show it.
params.multiqc_max_tools    = 20
params.multiqc_max_lines    = 12
params.multiqc_top_kmerseek = 5
// What the query FASTA holds, in words, for the head of the report: "human proteins from
// chromosome 6, a test subset". The metrics carry no record of which gene set built the
// query FASTA (a chromosome-6 subset and the whole proteome look the same in the parquet),
// so the run that knows says it here. Null means the head says "human proteins" and
// nothing about a subset. The Makefile's midi targets set it.
params.query_set_label = null

// One report covering SEVERAL runs' outdirs. Comma-separated, `-entry report` only.
//
// A run cannot always produce every arm it wants compared. Two alphabets that only exist
// in a newer kmerseek image have to run separately from the sweep whose cache must not be
// disturbed, and once they have, the honest picture is those two next to the baselines and
// the seventeen alphabets the earlier run already scored. Neither run's
// all_domain_metrics.parquet has both.
//
// What makes this cheap is that the per-arm parquets survive: scoreDomainCalls publishes
// one <tool>.<variant>.<species>.metrics.parquet per arm into <outdir>/metrics and the
// matching curve into <outdir>/curves, and aggregateMetrics is nothing but a concatenation
// of those. So the combined report re-runs aggregateMetrics over the union of the
// directories and is a couple of minutes of work with no search re-executed.
//
// The rejected alternatives, since both look simpler from a distance:
//
//   Publish the second run into the first run's outdir. The metrics directory would
//   indeed accumulate, but both runs also write all_domain_metrics.parquet there, and the
//   second one's aggregateMetrics only ever sees its OWN channel -- so finishing the
//   two-alphabet run would replace the full sweep's aggregate with a two-alphabet file.
//   Everything reading that path afterwards, `make multiqc` included, would quietly report
//   on two alphabets and no baselines.
//
//   Make aggregateMetrics glob a directory instead of taking a channel. Inside the main
//   workflow that severs the dependency between scoring and aggregation: a glob is
//   evaluated when the task is created, so it would aggregate whatever happened to be on
//   disk at that moment rather than waiting for the scoring tasks to finish.
//
// Reading directories is safe HERE, and only here, because `-entry report` runs after both
// runs have ended and executes no scoring task of its own.
params.report_outdirs = null

// An arm that scored zero calls everywhere stops the report by default: it is a broken arm
// rather than a result, and hhblits and folddisco sat in that state unnoticed for the whole
// life of this pipeline. See aggregate_domain_metrics.check_for_dead_arms.
//
// The partial report turns it off, and only the partial report. A snapshot of a run still
// going legitimately contains an arm whose search has not finished, and refusing to draw
// the other arms because of it defeats the point of looking early. The banner still prints
// either way, so nothing is quietly built over a zero.
params.allow_dead_arms = false

// A TARGET species whose annotation table has collapsed against its peers stops the report
// too, for the same reason and by the same route. Nothing fails when this happens: every
// task runs, exits 0, and publishes a valid file holding a near-zero result, and the report
// draws it as an evolutionary cliff. Ciona intestinalis has 28 UniProtKB/Swiss-Prot entries
// against 2_309-20_417 for every other target species in this benchmark, so on the
// Swiss-Prot truth set every one of the ten tools lost 30-130x of its calls at 550 Mya.
// See aggregate_domain_metrics.check_thin_target_annotation.
//
// --allow_dead_arms also waives this, because the partial report needs both waived for the
// same reason. Set this one on its own to publish a report over a species you have already
// decided is annotation-limited rather than distant.
params.allow_thin_targets = false

// --- reduced-alphabet information ceiling ---------------------------------
// The BPE boundary diagnostic: do the token boundaries ProtBERTa_2 learned on a 2-letter
// alphabet land on Pfam domain boundaries? See bin/hp_bpe_boundary_diagnostic.py.
//
// Off unless a tokenizer is named, because the tokenizer is a Zenodo download
// (doi 10.5281/zenodo.18256943) and compute nodes here have no outbound internet. Fetch it
// on a login node with `make bpe-tokenizer`, which writes data/protberta/, then pass
//   --bpe_tokenizer ../data/protberta/ProtBERTa_tokenizers.tar.gz
// ~30 s of CPU on one core at the default --bpe_max_proteins; wall time is dominated
// by the first read of the query FASTA. It is a go/no-go diagnostic, not a sweep.
params.bpe_tokenizer        = null
params.bpe_max_proteins     = 2000
params.bpe_null_replicates  = 3
// Residues of slack between a token boundary and a domain boundary. 0 is exact
// coincidence, which is the only version of the question that has a clean null.
params.bpe_tolerance        = 0

// Toggles
params.skip_kmerseek  = false
params.skip_baselines = false
params.skip_foldseek  = false
params.skip_folddisco = false

// Reseek (Edgar 2024, Bioinformatics btae687). Structure search over a ~8.6e10-state
// "mega-alphabet" -- it scales alphabet size UP where kmerseek scales it DOWN to two
// letters. Both working is itself the interesting result: it says alphabet size is not the
// binding constraint. Foldseek's ">20 letters gives only incremental gains" finding is
// disputed, so this is a live disagreement rather than settled ground.
params.skip_reseek = false
// -fast, -sensitive or -verysensitive; one is required. Strongest by default.
params.reseek_mode = "verysensitive"

// ProstT5 via Foldseek: predicts 3Di directly from amino acid sequence, so it needs NO
// structures on either side. That makes it the closest published thing to what kmerseek
// claims. structural signal without structure prediction. and therefore the baseline
// the paper most has to differentiate from. It still depends on Foldseek and on a target
// database, which is the differentiation the review points at.
params.skip_prostt5   = false
params.prostt5_weights = null   // null = use data/prostt5/weights if present, else fetch

// ProstT5 is a 3B-parameter T5 encoder and Foldseek runs it over each sequence whole, so
// peak memory scales with the SQUARE of sequence length (self-attention) times the number
// of threads holding a sequence at once. Titin (Q8WZ42) is 34_350 aa and sits in every
// human proteome file here; its attention matrix alone is far past any node's RAM, so it
// OOM-killed `createdb` before the search arm ever started. Sequences longer than this are
// dropped from BOTH sides of this arm -- target proteomes have their own giants -- and
// written to the published .prostt5_skipped.tsv.
//
// The cap is a real limit of ProstT5, not of the benchmark: no other arm here has it, and
// the eval's reachable-domain denominator is tool-independent, so these instances count
// against ProstT5's recall. That is the honest accounting. What must not happen is the
// gap going unrecorded, hence the skipped list. On the full human proteome a cap of 6000
// drops 11 proteins carrying 664 of 50_185 domain instances (1.3%); 8000 drops 4 proteins
// and 347 instances (0.7%). Raise it if the trace shows peak_rss with headroom to spare.
// Where the cached, target-side databases live. Defaults to outdir, but a run whose QUERY
// set differs while its TARGETS are identical -- the chr6 midi run against full proteomes --
// wants its own results directory and the SAME databases. Those databases are built only
// from the target proteome, so they are genuinely shared: pointing db_cache at the full
// run's outdir means the midi run builds each ProstT5 / foldseek / mmseqs / reseek /
// folddisco database once and the full run reuses it, instead of paying for ProstT5
// inference over nine proteomes twice.
params.db_cache = null
// Where kmerseek's index store lives, when it must NOT be the one beside every other
// tool's. Defaults to ${DB_CACHE}/kmerseek_index, so a run that does not set it behaves
// exactly as before.
//
// It exists because a kmerseek index is named
// <target>.<alphabet>.k<k>.lc<lc>.kmerseek.rocksdb and the name says nothing about which
// kmerseek built it. Running 0.4 against a store built by 0.3 means 0.4 finds indexes at
// the names it wants, checks the builder, and refuses them. The obvious workaround --
// point --db_cache somewhere fresh -- is wrong, and cost a run on 2026-09-24: db_cache is
// shared by Foldseek, MMseqs2, ProstT5, Reseek, Folddisco and HHblits too, so a fresh one
// makes all of them miss stores that were already built and rebuild databases that have
// no version conflict. Separating the one store that does have a conflict is the fix.
params.kmerseek_index_cache = null

params.prostt5_max_len = 6000

// ProstT5 on a GPU is one to two orders of magnitude faster than on CPU. Requires
// foldseek >= 10 (9.427df8a has no --gpu flag), a CUDA runtime visible in the
// container (--nv) and a GPU allocation from the scheduler; the sherlock profile sets
// the latter two. Set false to fall back to CPU without touching anything else.
params.prostt5_gpu = true

// GPU for the SEARCH stages is a separate question from ProstT5, and it exists so the
// paper can say every baseline was run at its best available setting. A reviewer reading
// "kmerseek is fast without structure" will ask whether the structure and profile
// baselines were given a GPU; without this flag the honest answer was no.
//
// Both pinned binaries do support it. foldseek 10.941cd33 and mmseqs2 18.8cc5c each carry
// `--gpu INT` on `search` and an undocumented-in-top-level-help `makepaddedseqdb`
// subcommand. The GPU prefilter refuses any target database that is not in the padded
// layout -- verified against both pinned images, which answer
//   Database <db> is not a valid GPU database / Please call: makepaddedseqdb <db> <db>_pad
// and exit before touching CUDA. mmseqsPaddedDb and foldseekPaddedDb build that layout;
// they run only when a GPU arm is actually requested, so a CPU run pays nothing.
//
// Only the TARGET side is padded. The query database is read unpadded in both tools,
// confirmed the same way. foldseek's own makepaddedseqdb handles the _ss (3Di) and _ca
// (coordinate) sub-databases as well as the amino-acid one, so one call covers a
// structure database.
//
// What this does NOT do is run the same algorithm faster. `--gpu 1` REPLACES the k-mer
// prefilter with an exhaustive ungapped-alignment prefilter in both tools: mmseqs drops
// from `prefilter -s 7` to `ungappedprefilter --prefilter-mode 1`, foldseek from
// `prefilter -s 9.5` to `ungappedprefilter`. So -s has no effect in GPU mode and the hit
// lists differ from the CPU arm's. That is why the GPU arms carry their own `variant`
// label and their own published region files rather than overwriting the CPU ones: they
// are a second measurement, not a cheaper copy of the first.
params.gpu_search = false

// Run both modes side by side in ONE invocation, restricted to the two arms that have a
// GPU path. Same databases, same query set, same scheduler session, one trace -- which is
// what makes the per-task comparison a comparison rather than two runs on two days.
// bin/gpu_search_benchmark.py turns the resulting trace into queries/s per tool per mode.
params.gpu_benchmark = false

// Deliberately NOT the `high_cpu` label. Threads are the multiplier on ProstT5's peak
// memory, so this arm buys RAM rather than cores; `high_cpu`'s 16 threads on 64 GB is
// exactly the shape that died. Set in the process body from params, because a bare
// `process { cpus = ... }` in a profile does not override a body directive while a
// `withLabel:`/`withName:` selector does.
// 8, not 16. ProstT5 inference scales with threads, but so does peak memory: at the
// 6000 aa cap a worst case of 8 concurrent long sequences is ~37 GB of activations plus
// the model, which fits 64 GB. 16 threads is the shape that OOM-killed the first run.
// Raising this further means lowering prostt5_max_len or raising prostt5_memory too.
params.prostt5_cpus   = 8
// Do NOT scale this down for a smoke test. ProstT5 is the same 3B-parameter model
// whatever the input size, so the floor here is the model plus one sequence's
// activations, not the number of sequences. A 16 GB `mini` override OOM-killed a
// 194-sequence run just as dead as the uncapped full one.
params.prostt5_memory = '64 GB'
params.prostt5_time   = '48h'

// folddisco, rebuilt with the ENTRYPOINT cleared. The upstream image sets
// ENTRYPOINT ["/usr/local/bin/folddisco"], which under Apptainer becomes the SIF runscript
// and stops Nextflow from running `/bin/bash .command.run` -- the task exits 1 with an
// entirely empty .command.out. Docker bypasses the entrypoint the way Nextflow invokes it,
// so this reproduces only on the cluster. See Dockerfile.folddisco.
params.folddisco_image = 'docker.io/olgabot/folddisco:2026-08-20-noentrypoint'
// metapredict_image is declared in nextflow.config, not here: a withName: selector there
// references it, and config is parsed before this file. See the note beside it.

// Per-domain-pair percent identity, the twilight-zone axis. Skipping it removes the
// stratification the central claim is stated on, so only skip for a quick smoke test.
params.skip_identity  = false

// Structure download. `--fetch_structures true` runs it as SLURM jobs, one per species,
// instead of on the login node where a multi-GB transfer gets killed.
params.fetch_structures = false
params.afdb_base = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest"

// Folddisco queries one structure per invocation, so ~19.4k human queries per species are
// spread over this many SLURM tasks rather than serialised into one.
params.folddisco_chunks = 20
params.folddisco_top    = 1000
params.run_hmmscan    = file(params.pfam_hmm).exists()

// ---------------------------------------------------------------------------
// Species: human is query-only; every other registry row is a possible target.
// ---------------------------------------------------------------------------
// The registry is assets/qfo_species.tsv, generated from a QfO release directory by
// bin/build_qfo_species_registry.py. It replaces the nine-row literal that used to sit
// here and the two other hardcoded copies of the same list (make_mini_testset.py's
// `proteomes` map, build_pfam_architectures.py's SPECIES_METADATA), which had already
// drifted apart in both length and key names.
//
// A label is a CACHE KEY. kmerseekIndex stores target indexes as
// <label>.<alphabet>.k<k>.lc<lc>.kmerseek.rocksdb and kmerseekSearch stores results as
// human_vs_<label>...regions.parquet, neither of which carries a release or a checksum.
// The registry generator pins and asserts the ten labels that already have caches for
// exactly that reason.
// Opt-in cross-species mode leaves the human benchmark defaults unchanged.
params.cross_species = false
params.cross_readonly_indexes = false
params.query_species = 'human'
params.species_registry = "${projectDir}/assets/qfo_species.tsv"

def registry_file = file(params.species_registry)
if (!registry_file.exists()) {
    error "Species registry not found: ${params.species_registry}\n" +
          "Generate it with:\n" +
          "  bin/build_qfo_species_registry.py --release <QfO dir> --out assets/qfo_species.tsv"
}

def registry_rows = registry_file.readLines().findAll { it.trim() }
def registry_header = registry_rows[0].split('\t') as List
['label', 'taxon', 'proteome', 'subdir', 'mya'].each { col ->
    if (!registry_header.contains(col)) {
        error "Species registry ${params.species_registry} has no '${col}' column; " +
              "regenerate it with bin/build_qfo_species_registry.py"
    }
}
def REGISTRY = registry_rows.drop(1).collect { line ->
    def cells = line.split('\t', -1) as List
    def rec = [registry_header, cells].transpose().collectEntries { k, v -> [(k): v] }
    [label   : rec.label,
     taxon   : rec.taxon,
     proteome: rec.proteome,
     subdir  : rec.subdir,
     // Divergence from human in MYA. Empty for every species that has no sourced value,
     // and null all the way through to scoreDomainCalls, which then omits --species-mya
     // rather than passing a made-up coordinate to the divergence axis.
     mya     : rec.mya?.trim() ? rec.mya.trim() as Integer : null]
}

def QUERY = REGISTRY.find { it.label == params.query_species }
if (!QUERY) error "Unknown query species: ${params.query_species}"
if (params.query_species != 'human' && !params.cross_species)
    error "Non-human queries require --cross_species true"
if (params.cross_species && (!params.skip_baselines || !params.skip_multiqc ||
        params.run_hmmscan || params.bpe_tokenizer || params.fetch_structures ||
        params.pfamn_dir || params.mcsa_dir ||
        (params.swissprot_dat && file(params.swissprot_dat).exists())))
    error "Cross-species mode currently supports kmerseek plus Pfam truth only; disable baselines, hmmscan, MultiQC and additional truth sets"

// Human is the query. It is never a target, and never appears in a target list.
def HUMAN = REGISTRY.find { it.label == 'human' }
if (!HUMAN) {
    error "No 'human' row in ${params.species_registry}; human is the query proteome"
}
def KNOWN_TARGETS = REGISTRY.findAll { it.label != (params.cross_species ? params.query_species : 'human') && (!params.cross_species || it.proteome.startsWith('UP')) }

// Human against itself: the all-against-all run.
//
// Every other arm asks "did the tool find titin's Ig domain in a MOUSE protein". This one
// asks it of another HUMAN protein, which is the only way to get a large number of SHORT
// correct matches: the question "where does k-mer rarity stop beating the E-value" is a
// question about matches under ~40 aa, and nine cross-species targets do not supply
// enough of them to answer it. Measured on 2026-09-23 from a 933-protein all-against-all:
// correct matches under 30 aa grow as proteins^2.07 (all-against-all gives N^2 pairs), so
// 933 proteins yield 10 and the 95% bootstrap band on the AUC is +-0.12 to +-0.19 -- too
// wide to separate two curves 0.11 apart. The registry's 20_600 human proteins put that
// band near +-0.01.
//
// Off by default, and human stays out of `--target_species all`, for the reason
// DEFAULT_TARGET_LABELS gives about the 77-row registry: nothing a bare `nextflow run` or
// an in-flight -resume expands to may widen because this file was pulled. Asking for it
// takes both --human_all_vs_all and naming human in --target_species.
//
// The query-side warning on kmerseekIndex does NOT apply here. It rejects making human the
// target of a SPECIES query, which moves the scored interval onto the species protein.
// Here both sides are human and the scored interval is a human domain instance either way,
// which is what the benchmark's unit has always been.
params.human_all_vs_all = false

// The nine the benchmark has always run, in divergence order, and still the default.
//
// NOT "every row in the registry". The registry now holds all 77 QfO targets, and making
// that the default would widen `make run`, `make run-midi` and every -resume of an
// in-flight sweep from 9 targets to 77 the moment this file was pulled -- the same trap
// EXTRA_ENCODINGS is split out to avoid on the alphabet axis. The wide run asks for its
// targets explicitly, so the default matrix is byte-for-byte what it was.
def DEFAULT_TARGET_LABELS = ['mouse', 'chicken', 'zebrafish', 'ciona', 'fly', 'worm',
                             'yeast', 'arabidopsis', 'ecoli']
def ALL_SPECIES = DEFAULT_TARGET_LABELS.collect { label ->
    def row = REGISTRY.find { it.label == label }
    if (!row) {
        error "Default target '${label}' is missing from ${params.species_registry}"
    }
    row
}

def requested = params.target_species ?: params.species
def SPECIES
if (!requested) {
    SPECIES = params.cross_species ? KNOWN_TARGETS : ALL_SPECIES
}
else if (requested.toString().trim().toLowerCase() == 'all') {
    // Every QfO target, registry order (kingdom then label). Spelled as a word because
    // listing 77 labels on a command line is how one gets silently dropped.
    SPECIES = KNOWN_TARGETS
}
else {
    def wanted = requested.tokenize(',')*.trim().findAll { it }
    // Human is targetable only when the flag says so, and never through 'all' above.
    def targetable = !params.cross_species && params.human_all_vs_all ? KNOWN_TARGETS + [HUMAN] : KNOWN_TARGETS
    def unknown = wanted - targetable*.label
    // Named-but-unknown is an error, not a silent drop. `--target_species mouse,mosue`
    // otherwise runs one species and reports nine.
    if (unknown) {
        error "Unknown target species: ${unknown.join(', ')}.\n" +
              "Known targets are the ${KNOWN_TARGETS.size()} non-human rows of " +
              "${params.species_registry}; '--target_species all' selects them all. " +
              (unknown.contains('human')
                 ? "human is the QUERY. To search it against itself as well, pass " +
                   "--human_all_vs_all and name human in --target_species; see the " +
                   "note on params.human_all_vs_all."
                 : "")
    }
    // Ordered as the user asked, so a hand-written subset reads back the way it was typed.
    SPECIES = wanted.collect { l -> targetable.find { it.label == l } }
}

if (params.cross_species && SPECIES.any { it.label == params.query_species })
    error "Within-species searches are excluded in cross-species mode"

if (SPECIES.isEmpty()) {
    error "No target species matched '${requested}'. Known targets: " +
          "${KNOWN_TARGETS*.label.join(', ')} (human is the query and is not a target)"
}

// ---- HHblits: which targets it is worth spending profile-profile time on -------------
//
// HHblits is the most expensive sequence arm by a wide margin: 555 CPU-hours across nine
// targets in the run-midi/run-midi-plus traces, against 28 for phmmer and 12 for MMseqs2,
// plus another 55 building the per-species profile databases. Across the 23 bacteria and
// 7 archaea of the full QfO set that is thousands of CPU-hours for the arm least likely
// to say anything the cheaper ones do not.
//
// null means every kingdom, so nothing changes for a run that does not set it.
params.hhblits_kingdoms = null

def HHBLITS_KINGDOMS = params.hhblits_kingdoms
    ? params.hhblits_kingdoms.toString().tokenize(',')*.trim().findAll { it }
    : null
if (HHBLITS_KINGDOMS != null) {
    def known_kingdoms = REGISTRY*.subdir.unique()
    def bad = HHBLITS_KINGDOMS - known_kingdoms
    if (bad) {
        error "--hhblits_kingdoms names unknown kingdom(s): ${bad.join(', ')}. " +
              "The registry has ${known_kingdoms.join(', ')}."
    }
}

// The kingdom filter, plus the nine original targets unconditionally.
//
// That second clause is not a hedge. Those nine are already scored and sit in the shared
// outdir, so including them costs no CPU -- every task is a cache hit. Excluding ecoli for
// being a bacterium would therefore save nothing and would DELETE a paid-for arm from the
// report, because aggregateMetrics reads the scoring channel rather than globbing the
// published metrics directory: an arm that does not run this time is absent from
// all_domain_metrics.parquet even though its parquet is still on disk.
def HHBLITS_SPECIES = HHBLITS_KINGDOMS == null
    ? SPECIES
    : SPECIES.findAll { it.subdir in HHBLITS_KINGDOMS || it.label in DEFAULT_TARGET_LABELS }

// HP-family alphabets at low ksize need far more RAM than everything else: a handful of
// k-mers absorb a large share of the proteome, and the inverted index scales with the
// most-degenerate k-mer's occurrence count. Size for the known-risk zone up front rather
// than retrying into it -- each retry costs a full SLURM requeue.
// What blows up memory is a SATURATED k-mer keyspace, not a particular alphabet family.
// When classes^ksize is small relative to the number of k-mers in the proteome, every key
// is occupied many times over, each query k-mer matches a large share of the targets, and
// both the inverted index and the region output explode.
//
// The old rule keyed on the alphabet NAME (hp_*2/hp_*3 at ksize<=20). It flagged 40 combos
// and missed protein20 k=4: 20^4 = 160_000 keys against ~11.3M proteome k-mers, the whole
// keyspace occupied ~70 times over. That combo OOM-killed a task -- and the model predicts
// 70.6 k-mers per key where the task's own index log reported mean 70.50. The rule below
// flags 47 of the 184 alphabet x ksize combos, including every low-ksize case in the
// non-HP alphabets that a name-based rule cannot see.
def DB_CACHE = params.db_cache ?: params.outdir
def KMERSEEK_INDEX_CACHE = params.kmerseek_index_cache ?: "${DB_CACHE}/kmerseek_index"

// Three runs have now died on the same unstage failure, on three different directory
// outputs under storeDir (foldseekDb, prostt5Db, kmerseekIndex), and each time it had to
// be diagnosed from scratch because the only thing Nextflow prints is a bare `mv` error.
// The message below is the diagnosis, attached to the failure that produces it.
//
// What it cannot do is prevent the failure. The move runs host-side in .command.run,
// outside the container, after the task's own script has already succeeded, so no guard in
// a `script:` block sits in front of it. See the note on kmerseekIndex's errorStrategy for
// why retrying it does not work either.
workflow.onError {
    if (workflow.errorReport?.contains('Directory not empty')) {
        log.error """
        |
        |Two writers built the same storeDir entry. Nextflow reads the store when it CREATES
        |a task and never re-checks -- not at dispatch, not on a retry -- so both tasks did
        |the full build, and the loser's `mv` failed because a directory will not move onto
        |a non-empty directory of the same name. Only DIRECTORY outputs can fail this way;
        |file outputs overwrite silently.
        |
        |The winner's entry in the store is COMPLETE. The move is a same-filesystem rename,
        |so it either happened whole or not at all, and the run that reported this error is
        |the one that lost. Nothing needs repairing.
        |
        |Where the second writer comes from, in order of likelihood:
        |  1. Tasks left over from a previous run. Killing the Nextflow driver does not
        |     cancel jobs it already submitted. Check with `squeue -u \$USER` and wait for
        |     it to drain -- the terminal returning is not the same as the queue emptying.
        |  2. Another pipeline running now against the same --db_cache (${DB_CACHE}).
        |  3. Two tasks inside THIS run naming one entry. The combo guard in the kmerseek
        |     block rejects the way that used to happen; if it fires anyway, that is a new
        |     path and worth tracking down rather than working around.
        |
        |To continue: confirm the queue is empty, then re-run with -resume. The entry now
        |exists, so the task becomes a store hit and costs nothing.
        """.stripMargin()
    }
}

// One error strategy for every process that has no reason of its own to decide otherwise.
//
// Nextflow's default is `terminate`: the FIRST failure kills every task still running. On
// 2026-09-05 that turned one hhblitsBuildDB task into a dead run -- zmays came back with
// no exit status at all, and 582 tasks in flight went with it, including hhblitsSearch and
// kmerseek arms that had been running for hours. Nothing about that task was wrong. It was
// killed by the cluster.
//
// So: retry the failures the cluster inflicts, and hand every other failure to `finish`,
// which stops submitting new work but lets the tasks already running complete and write
// their results. Three exit conditions count as a kill:
//
//   Integer.MAX_VALUE   no .exitcode file was written at all -- a cgroup OOM kill, a
//                       walltime kill, a node failure, a preemption. Nextflow uses this
//                       as the sentinel and reports it as "terminated for an unknown
//                       reason -- Likely it has been terminated by the external system"
//                       (TaskProcessor compares task.exitStatus against Integer.MAX_VALUE
//                       to choose that message). It is 2147483647, so it is NOT in
//                       128..143, which is why the idiom used elsewhere in this file never
//                       fired on the failure that motivated this and every process using
//                       it fell through to its non-retry branch.
//   null                the field is a nullable Integer; kept for the paths that leave it
//                       unset. `null in 128..143` is false as well.
//   128..143            the wrapper caught the signal and reported 128 + signo.
//
// Deliberately NOT retried: exit 1 and friends. A deterministic script error would fail
// `retries` more times and cost that many more reservations to reach the same place, and
// for the storeDir processes exit 1 is also how the "Directory not empty" unstage
// collision arrives -- see the note on kmerseekIndex's errorStrategy for why retrying that
// one was measured to make things worse rather than better.
//
// The attempt cap lives here rather than being left to maxRetries because an exhausted
// `retry` is not the same as `finish`: it fails the run. Every path out of this closure
// ends at `finish`, so a task that cannot be made to work costs its own arm and nothing
// else. `retries` still has to match the process's own maxRetries, which is the number
// that actually bounds the attempts.
//
// The kill test itself lives in killedByCluster so that retryOnKillElseIgnore below can
// share it rather than restate the three conditions and drift.
def killedByCluster = { task ->
    def status = task.exitStatus
    status == null || status == Integer.MAX_VALUE || status in 128..143
}

def retryOnKill = { task, int retries = 2 ->
    (killedByCluster(task) && task.attempt <= retries) ? 'retry' : 'finish'
}

// kmerseekSearch's variant: a kill that has used up its retries is ignored, not finished.
//
// retryOnKill hands an exhausted kill to `finish`, which stops the run. For every other
// process that is right, but for the search sweep it is not. A reduced-alphabet combo at
// low k (gbmr7 k9-12, gbmr4 k12-13, polarity4 k10-13 on the 2026-09-10 run) can be
// infeasible on the memory it can get, and an infeasible combo is an expected outcome of
// sweeping alphabet against ksize, not a broken run. Stopping the run on it strands every
// other arm behind it.
//
// Ignoring is safe here because of how kmerseekSearch fails. Its script re-raises a
// signal exit of kmerseek itself (see the note in the script), so a killed search
// produces no regions parquet and storeDir stays empty for that combo. An ignored task
// emits nothing, so the arm never reaches scoreDomainCalls, and a later -resume finds
// the store empty and runs the search again. A missing arm is honest. What the pipeline
// did before this was store the kill as a zero-byte parquet, which storeDir then served
// as "done" on every later run and scoring read as recall 0 forever: 178 of the 227
// empty region files on the 2026-09-10 run were exit 137, not empty results.
//
// Memory sizing is what makes the retries worth having: kmerseekSearchMemory multiplies
// by task.attempt under a params.kmerseek_memory_max of 128 GB, and hns has 15 nodes with
// 1 to 1.5 TB, so attempts 2 and 3 (256 and 384 GB) can be placed.
//
// A non-kill failure still goes to `finish`. A script error is a bug, and a bug must stop
// the run rather than quietly cost an arm.
//
// A kill can also arrive as exit 1. Nextflow's task wrapper (.command.run) runs
// `kill $mem_proc` in an ERR trap when the script exits nonzero. $mem_proc is the
// wrapper's memory watcher, which stops on its own once the task is gone. When it has
// already stopped, that `kill` fails with "No such process" and its status, 1, replaces
// the script's 137 in .exitcode. On 2026-11-11 this stopped run-midi-plus: the search of
// human against arabidopsis (gbmr7 k9, 288 GB, SLURM job 51896627) was killed, the script
// exited 137, Nextflow recorded 1, and the 1 went to `finish`. So the script also leaves
// an empty file named KMERSEEK_KILL_MARKER in its work directory before it re-raises a
// kill, and searchScriptSawKill reads it. Each attempt gets a new work directory, so a
// marker never carries over to a retry.
def KMERSEEK_KILL_MARKER = '.kmerseek_search_killed'

def searchScriptSawKill = { task ->
    try {
        task.workDir != null &&
            java.nio.file.Files.exists(task.workDir.resolve(KMERSEEK_KILL_MARKER))
    } catch (Exception e) {
        log.warn "could not look for ${KMERSEEK_KILL_MARKER} in ${task.workDir}: ${e}"
        false
    }
}

def retryOnKillElseIgnore = { task, int retries = 2 ->
    if (!killedByCluster(task) && !searchScriptSawKill(task)) return 'finish'
    if (task.attempt <= retries) return 'retry'
    log.warn "${task.process} (${task.tag}) was killed on attempt ${task.attempt} of " +
             "${retries + 1} at ${task.memory}; ignoring it. Nothing is stored for this " +
             "combo, so -resume will try it again."
    'ignore'
}

// Shell helpers both kmerseek processes paste into their scripts to time themselves.
//
// The kmerseek arm is the only one on storeDir rather than publishDir, and a storeDir hit
// executes no task, so Nextflow writes no trace row for it. Every resource figure in the
// MultiQC report is joined off that trace, which is why kmerseek's throughput and
// CPU-hours came out blank while foldseek and prostt5 were populated. Splitting
// kmerseekIndexAndSearch into kmerseekIndex + kmerseekSearch made it structural: the 3294
// target indexes now live in a shared DB_CACHE, so the hit is the normal case. Timing
// inside the task and storing the record next to the result is what survives that.
//
// Single-quoted so Groovy leaves the shell's own $ alone.
def KMERSEEK_TIMER_SH = '''# GNU date's %N is nanoseconds. BSD date (macOS, when this runs without a container)
    # prints a literal N instead, so fall back to whole seconds rather than emit a number
    # that is silently wrong by six orders of magnitude.
    _now_ms() {
        local t
        t=$(date +%s%N)
        case "$t" in
            *N) echo $(( $(date +%s) * 1000 )) ;;
            *)  echo $(( t / 1000000 )) ;;
        esac
    }
    _elapsed_s() { awk -v a="$1" -v b="$(_now_ms)" 'BEGIN{ printf "%.3f", (b - a) / 1000 }'; }'''

// Class count is the trailing number in every encoding name: protein20, gbmr4,
// hp_lehninger_hpc3, hp_thomas_dill_no_c2.
def alphabetClasses = { label ->
    // random2_07 is partition 7 of the 2-class draws (notebook 246): the class count is
    // the number before the underscore, and 07 read as a class count would size memory for
    // a 1-letter alphabet.
    def r = label =~ /^random(\d+)_\d+$/
    if (r) return (r[0][1] as int)
    def m = label =~ /(\d+)$/
    m ? (m[0][1] as int) : 20
}

// How big the k-mer keyspace is, in bits: ksize x log2(alphabet cardinality). This is the
// one number that predicts kmerseek's memory, and it is what replaced the old
// `isSaturated` HARD THRESHOLD against a proteome k-mer count. That threshold sorted every
// combo into a saturated branch (scaled) and an unsaturated one (flat 32 GB), and its own
// comment already recorded the failure mode: the hungriest tasks in the sweep were the
// ones sitting just OUTSIDE it. The trace bears that out -- see kmerseekSearchMemory.
def keyspaceBits = { label, ksize ->
    ksize * (Math.log(alphabetClasses(label)) / Math.log(2.0d))
}

// kappa per alphabet, read once. See params.kmerseek_extend.
def KAPPA = file("${projectDir}/assets/kappa_by_alphabet.pfam_a_38.2_seed_pairs_20-30pct_identity.tsv").readLines()
    .findAll { it.trim() && !it.startsWith('#') && !it.startsWith('alphabet\t') }
    .collectEntries { line -> def f = line.split('\t'); [(f[0]): f[2] as double] }

// 2 -> "2", 1.5900 -> "1.59": the one spelling used in index names and on the command line,
// because kmerseek looks the stored fit up by exact penalty and X-drop.
def penaltyString = { double c ->
    def s = String.format('%.2f', c)
    s.replaceAll(/0+$/, '').replaceAll(/\.$/, '')
}

// The mismatch penalty C for one alphabet, as a string. '' when extension is off. An alphabet
// with no measured kappa gets params.kmerseek_unmeasured_penalty, which is '' unless a run
// sets it; a set value also gives an unmeasured alphabet that ran exact-only before, such as
// funcgroups8, a C arm.
params.kmerseek_unmeasured_penalty = ''
def extendPenalty = { label ->
    if (!params.kmerseek_extend) return ''
    if (!KAPPA.containsKey(label)) return params.kmerseek_unmeasured_penalty.toString()
    double kappa = KAPPA[label]
    int n = alphabetClasses(label)
    penaltyString(-Math.log(1.0d - kappa) / Math.log(1.0d + kappa * n - kappa))
}

def extendXdrop = { String c ->
    penaltyString((params.kmerseek_extend_xdrop_per_penalty as double) * (c as double))
}

def kaQueries = { label, ksize ->
    int nq = params.kmerseek_ka_queries as int
    double bits = keyspaceBits(label, ksize as int)
    double base = params.kmerseek_ka_queries_bits_base as double
    if (nq <= 0 || bits <= base) return nq
    double per = params.kmerseek_ka_queries_bits_per_doubling as double
    int n = (int) Math.round(nq * Math.pow(2.0d, (bits - base) / per) / 50.0d) * 50
    Math.min(params.kmerseek_ka_queries_max as int, n)
}

// Ceiling on a kmerseek search request, before the retry multiplier. Sized for full QfO
// proteomes; a mini/smoke run indexes a few hundred sequences and needs nothing like it,
// so the `mini` profile lowers this and kmerseek_memory_floor together rather than forcing
// a 128 GB request for a 300-protein test set.
//
// 128 GB, not the 32 GB the old flat branch used. The measured worst cases are censored AT
// 32 and 64 GB (see the note on kmerseekSearchMemory below), so 32 was not a ceiling that
// anything fit under -- it was the wall those tasks were hitting.
params.kmerseek_memory_max = '128 GB'

// scoreDomainCalls is ~10_179 tasks on a full run, and a flat 96 GB for all of them is a
// 5.8 TB standing ask at maxForks 60 -- it queues rather than runs. Size from the actual
// input instead: the region file IS the thing that gets loaded, joined against the domain
// map and expanded, so its compressed size predicts the peak far better than the combo
// name does. HP at low ksize produces the big files and still gets the big allocation;
// the median combo stops asking for 96 GB it never touches.
//
// The multiplier is compressed-bytes to peak RAM, and it is deliberately generous: the
// join in transfer_domains multiplies rows before it filters them. Retries double it, so
// an underestimate costs one requeue rather than a dead task.
params.score_memory_base   = '8 GB'
params.score_memory_per_mb = 120     // MB of RAM per compressed MB of regions
params.score_memory_max    = '96 GB' // the old flat value, now a ceiling rather than a floor
// The ceiling AFTER the retry multiplier, which matters now that every failure retries and
// not just a signal. Retries double the ask, so a task starting at the 96 GB cap would be
// asking for 384 GB on its last attempt. Only 15 of hns's 136 nodes have that much (12 at
// 1 TB, 3 at 1.5 TB; the other 121 are 192-256 GB, per `sinfo -p hns -N -o '%m'` on
// 2026-09-11), so such a task waits for one of those fifteen behind every other big job.
// Raise this only after checking that output again.
params.score_memory_retry_max = '128 GB'

// How finely scoreDomainCalls batches its arms. One task per species put all ~415 arms of
// every tool in one job, which has two costs. Memory is sized from the LARGEST file in the
// group, so every arm ran inside a reservation only the greediest one needed; and a failure
// on arm 12 destroyed the work of the other 818.
//
// Arms are scored sequentially, so a smaller group does not lower any single arm's peak.
// What it lowers is the reservation the other arms sit inside, and how much work one
// failure costs.
//
// The truth set is NOT one of these axes. Every truth set is scored inside whichever task
// holds the arm, because splitting on it would fault the arm's region file in once per
// truth set and that file is the only large thing scoring reads.
//
//   species    one task per species. The old behaviour, ~9 tasks.
//   tool       one per (species, tool). Isolates the baselines, which are the
//              memory-hungry arms, but still leaves ~406 kmerseek arms in one group.
//   alphabet   as `tool`, with kmerseek split again by alphabet: ~28 groups per species,
//              ~250 tasks for a full sweep. Region file sizes within one alphabet are
//              similar, so this is the setting where the memory estimate is actually tight.
//
// Finer is affordable only because the searches are done and cached. The per-arm shape was
// ~10_100 jobs and hit Sherlock's submission rate limit, which is what grouping was for;
// coarsen this if a run ever has to rebuild the searches too.
params.score_group_by = 'alphabet'

def scoreMemory = { regions, attempt ->
    long mb     = Math.max(1L, (regions.size() as long).intdiv(1024L * 1024L))
    long estMb  = MemoryUnit.of(params.score_memory_base).toMega() + mb * (params.score_memory_per_mb as long)
    long capMb  = MemoryUnit.of(params.score_memory_max).toMega()
    long ceilMb = MemoryUnit.of(params.score_memory_retry_max).toMega()
    MemoryUnit.of("${Math.min(Math.min(estMb, capMb) * attempt, ceilMb)} MB")
}

// Target proteome size, in MB of FASTA, that the search allocation is sized for.
// Zebrafish is the largest QfO proteome at 16.7 MB. Ecoli is 1.8 MB.
params.kmerseek_reference_proteome_mb = 17
// Nothing drops below this however small the proteome or however large the keyspace.
// RocksDB write buffers and the zstd output stream cost the same regardless of how little
// goes through them, and protein20 at k=11-13 still peaked at 7.00 GB.
params.kmerseek_memory_floor = '10 GB'

// ===========================================================================
// kmerseek memory as a function of ksize and alphabet cardinality
// ===========================================================================
//
// Basis: 4_299 COMPLETED kmerseek tasks with a peak_rss, from the 2026-08-25, -26 and -27
// Sherlock traces. 15 alphabets from 2 to 20 classes, ksize 5-30, nine target proteomes.
//
// The single predictor is KEYSPACE BITS, ksize x log2(classes). Memory halves for every
// 6.8 bits of keyspace: an envelope fitted to the per-bits maximum, gbmr7 excluded, is
//
//     peak GB  =  292 * exp(-0.1017 * bits)          (r on the bucket maxima, monotone)
//
// which is 47 GB at 18 bits falling to 1.2 GB at 54. In k terms that is one halving per
// ~7 residues on a 2-letter alphabet and per ~1.6 residues on protein20. Measured maxima
// against the envelope: 63.9 GB at 18 bits (mmseqs12 k=5), 62.1 at 19 (hp_kyte_doolittle2
// k=19), 32.0 at 24 (gbmr4 k=12), 11.3 at 32, 3.0 at 44, 2.4 at 54.
//
// Why bits and not the old saturation threshold. `isSaturated` compared classes^ksize
// against a proteome k-mer count and branched hard. Everything on the flat 32 GB side got
// the same ask whether it needed 2 GB or more than 32, and the trace shows 59 tasks whose
// peak_rss came within 5% of their request -- every gbmr7 k=9-14 task and every gbmr4
// k=12-13 task, pinned at exactly 32.00 or 64.00 GB. A peak that equals the request to two
// decimals across nine different species is a cgroup ceiling, not a coincidence: those
// tasks were clipped, so their true peaks are unknown and are lower bounds.
//
// gbmr4 and gbmr7 do not follow the rule and are carried as named exceptions rather than
// smoothed away. Their peaks are censored -- gbmr7 at every ksize from 9 to 14, gbmr4 at
// k=12-13 -- and gbmr7's do NOT scale with the target proteome: ecoli, a 1.8 MB proteome,
// also hit 31.8 GB. Nothing in the keyspace model explains that.
//
// Their floors are set ABOVE the clip they were measured at, not at it. A censored peak is
// a lower bound, so sizing to it is sizing to a number the task was already exceeding:
// gbmr7 clipped at 64.00 GB gets 96, gbmr4 clipped at 32.00 GB gets 48. Both are provisional
// and both should be re-measured with a request they cannot reach -- until then these are
// the only two entries in the sweep whose true peak is unknown.
params.kmerseek_memory_bits_base = 300    // GB at zero bits, before headroom
params.kmerseek_memory_bits_decay = 0.1017 // per bit; 6.8 bits per halving
// Multiplier on top of the envelope. 2.3, chosen against the measured minimum rather than
// the median: at 2.0 no task in the 4_299-task basis is under-sized, but the five hottest
// corners (fly/mouse dayhoff6 k=8, zebrafish/fly hp_kyte_doolittle2 k=19, zebrafish gbmr4
// k=14) clear their own peak by only 1.13-1.40x, and those peaks are maxima over nine
// species rather than a bound. 2.3 takes the worst case to 1.30x. At 1.6x, 15 tasks are
// under-sized outright.
//
// This is the knob that trades footprint against requeues, and it is the reason the search
// saving here is modest (~5%) while the index saving is large. Lower it only with a run
// that shows the hot corners sitting well under their ask.
params.kmerseek_memory_headroom = 2.3
// Share of the search allocation that does NOT scale with the target proteome. The query
// side is human either way, so a small target does not make the task small: yeast at 3 MB
// still peaked at 25.7 GB on gbmr4 k=12. Scaling linearly to zero under-sized it.
params.kmerseek_memory_size_floor_frac = 0.55
// Alphabets the bits model provably does not fit, as a staircase of measured floors.
// Format 'label:GB:maxKsize', comma-separated, several entries per label allowed; the
// TIGHTEST bracket wins, that is the entry with the smallest maxKsize still >= this ksize.
// Overridable from the CLI.
//
// The ksize bound is load-bearing. gbmr4 was clipped at k=12-13 and peaked at 5.3 GB by
// k=21; a single floor applied at every ksize would hand 48 GB to combos measured at a
// tenth of it and give back most of the saving. Each bracket covers the regime it was
// measured in and nothing else.
//
// Each figure is 1.5x the worst peak measured inside its bracket:
//   gbmr7 k<=14  96  (peaks 31.9-64.0, mostly censored -- lower bounds)
//   gbmr7 k<=16  44  (peaks 19.5-29.4, uncensored)
//   gbmr7 k<=18  22  (peaks 11.3-14.5, uncensored)
//   gbmr4 k<=13  48  (peaks 32.00 at both k, censored at 6 and 4 of 9 species)
// gbmr4 needs no bracket above k=13: the envelope already clears its k=14 peak of 27.2 GB.
params.kmerseek_memory_unmodelled = 'gbmr7:96:14,gbmr7:44:16,gbmr7:22:18,gbmr4:48:13'

// kmerseekIndex is sized SEPARATELY from kmerseekSearch and that is the largest single
// saving here. Across 1_500 completed index tasks the peak was 7.00 GB and it tracks the
// target proteome and nothing else -- 0.91 GB at 1.8 MB (ecoli) rising to 7.00 GB at
// 16.7 MB (zebrafish), with no ksize or alphabet signal at all. The two processes shared
// one closure, so every index task was asking a search-sized 32-128 GB. Mean request over
// those 1_500 tasks was 42.6 GB against a 7.00 GB worst case.
params.kmerseek_index_memory_max = '16 GB'

def kmerseekUnmodelledFloorMb = { label, ksize ->
    def brackets = (params.kmerseek_memory_unmodelled as String).tokenize(',')
        .collect { it.trim() }.findAll { it }
        .collect { it.tokenize(':') }
        .findAll { it[0] == label }
        .findAll { it.size() < 3 || (ksize as int) <= (it[2] as int) }
    if (!brackets) return 0L
    // Tightest bracket wins: the smallest maxKsize that still covers this ksize. An entry
    // with no maxKsize applies at every ksize and sorts last.
    def best = brackets.min { it.size() > 2 ? (it[2] as int) : Integer.MAX_VALUE }
    (long) ((best[1] as double) * 1024L)
}

// Index memory: linear in the target proteome, capped, with the shared floor.
// 2 GB + 0.9 GB per MB of FASTA gives >= 2.2x headroom on every one of the 1_500 measured
// tasks. The slope is what the measurements say: 0.91 GB at 1.8 MB (ecoli) rising to
// 7.00 GB at 16.7 MB (zebrafish) is ~0.41 GB/MB, so this is a little over 2x that.
def kmerseekIndexMemory = { targetBytes, attempt ->
    long mb     = Math.max(1L, (targetBytes as long).intdiv(1024L * 1024L))
    long estMb  = (long) ((2.0d + 0.9d * mb) * 1024L)
    long capMb  = Math.min(MemoryUnit.of(params.kmerseek_index_memory_max).toMega(),
                           MemoryUnit.of(params.kmerseek_memory_max).toMega())
    long floorMb = Math.min(capMb, MemoryUnit.of(params.kmerseek_memory_floor).toMega())
    MemoryUnit.of("${Math.max(floorMb, Math.min(capMb, estMb))} MB") * attempt
}

// Search memory: the keyspace-bits envelope, scaled by target proteome size down to
// kmerseek_memory_size_floor_frac, raised to any measured floor the model does not fit,
// and clamped between kmerseek_memory_floor and kmerseek_memory (the ceiling).
//
// Effect on the 4_299-task basis: 0 tasks under-sized, total kmerseek reservation down
// 37% (183_482 -> 115_779 GB-tasks), index down 72% and search down 15%.
def kmerseekSearchMemory = { label, ksize, targetBytes, attempt ->
    long mb      = Math.max(1L, (targetBytes as long).intdiv(1024L * 1024L))
    double frac  = params.kmerseek_memory_size_floor_frac as double
    double sizeF = frac + (1.0d - frac) *
                   Math.min(1.0d, mb / (params.kmerseek_reference_proteome_mb as double))
    double gb    = (params.kmerseek_memory_headroom as double)
                   * (params.kmerseek_memory_bits_base as double)
                   * Math.exp(-(params.kmerseek_memory_bits_decay as double)
                              * keyspaceBits(label, ksize))
                   * sizeF
    long estMb   = (long) (gb * 1024L)
    long capMb   = MemoryUnit.of(params.kmerseek_memory_max).toMega()
    // The unmodelled floor is clamped by the ceiling too, so a mini run that lowers the
    // ceiling to 8 GB does not get a 96 GB gbmr7 request on a 300-protein test set.
    long floorMb = Math.min(capMb,
                            Math.max(MemoryUnit.of(params.kmerseek_memory_floor).toMega(),
                                     kmerseekUnmodelledFloorMb(label, ksize)))
    MemoryUnit.of("${Math.max(floorMb, Math.min(capMb, estMb))} MB") * attempt
}

// Wall clock for a batched scoring task, from the TOTAL bytes it will read. One task now
// scores every arm of a group against every truth set, sequentially, so time is additive
// over both where memory is not.
//
// The rate is deliberately pessimistic. scoreDomainCalls timings measured so far are all
// yeast on protein/dayhoff, reading 7.9-8.3 MB with no spread, so they cannot calibrate
// anything -- a regression on them gives r2 = 0.00. Until a batched run produces real
// numbers, this is a bound rather than a fit, and the floor matters more than the slope.
params.score_time_base_min    = 30
params.score_time_per_mb_sec  = 6
params.score_time_max_hours   = 24

// Each arm is scored once per dedup-transfer mode inside the same task (see
// dedup_transferred_calls in evaluate_domain_calls.py). Reading the regions and the truth
// table is shared, transferring and scoring is not, so the wall clock scales with the
// number of modes. Kept as a list so the count and the flag passed to the script cannot
// disagree -- the previous shape of this bug was a walltime cut using a measurement that
// did not include the work being timed.
params.dedup_transfer_modes = ['off', 'on']

// n_truth is the number of truth sets scored inside ONE task. They share a task so that
// each arm's region file is faulted in once rather than once per truth set, and the passes
// are sequential, so wall clock multiplies by them exactly as it does by the dedup modes.
def scoreTime = { regions, n_truth, attempt ->
    def files = regions instanceof List ? regions : [regions]
    long mb   = Math.max(1L, files.sum { (it.size() as long) }.intdiv(1024L * 1024L))
    int  nmod = Math.max(1, (params.dedup_transfer_modes as List).size())
    int  nts  = Math.max(1, n_truth as int)
    long mins = (params.score_time_base_min as long) * nts
                + (mb * (params.score_time_per_mb_sec as long) * nmod * nts).intdiv(60L)
    long cap  = (params.score_time_max_hours as long) * 60L
    Duration.of("${Math.min(mins, cap) * attempt} min")
}

// One place decides which scoring group an arm belongs to, and it is used both to COUNT
// the arms in a group and to key the group itself. Two expressions would drift, and the
// failure is quiet: a count that never matches its key leaves the group waiting for arms
// that will never arrive, released only when the whole channel closes.
def kmerseekGroup = { String alphabet -> "kmerseek:${alphabet}" }

// Returns null when a kmerseek variant carries no readable alphabet, so the caller can
// name the offending string rather than silently grouping it somewhere arbitrary.
def scoreGroup = { String tool, String variant ->
    if (params.score_group_by == 'species') return 'all'
    if (tool != 'kmerseek' || params.score_group_by == 'tool') return tool
    def m = (variant =~ /^(.+)_k\d+_lc(?:True|False)$/)
    m ? kmerseekGroup(m[0][1]) : null
}

// kmerseekMemory used to live here: one closure for both kmerseek processes, branching on
// isSaturated(). It has been replaced by kmerseekIndexMemory and kmerseekSearchMemory
// above, which size the two separately and grade on keyspace bits instead of a hard
// threshold. Do not reintroduce it -- it reads params.kmerseek_memory and
// params.kmerseek_memory_hp_lowk, and neither exists any more, so it does not fail at
// parse time but throws on MemoryUnit.of(null) once a task is actually created.

// The trace file the MultiQC resource sections read. Resolved through a closure, never
// at parse time: `trace.file` is created by Nextflow's observer as the run starts, so a
// `file()` evaluated while the workflow is still being built can miss it. Calling this
// from inside a channel operator defers it until the upstream process has finished, by
// which point the file exists and holds every completed task.
//
// --report_trace wins: that is a `-entry report` run naming an earlier run's trace, and
// passing it also switches this run's own trace off so the file cannot be truncated out
// from under the read. Otherwise this run's own trace, then the newest one in the launch
// directory, then a sentinel -- a missing trace drops the resource sections and leaves the
// accuracy ones working, rather than failing a whole run over a report.
def resolveTrace = { ->
    for (candidate in [params.report_trace, params.trace_file]) {
        if (!candidate) continue
        def f = file(candidate)
        if (f.exists()) return f
    }
    def found = file("${launchDir}").listFiles()?.findAll { it.name.endsWith('.trace.txt') }
    if (found) return found.max { it.lastModified() }
    return file("${projectDir}/assets/NO_TRACE")
}

// ===========================================================================
// GROUND TRUTH — query-side Pfam domain instances
// ===========================================================================

process buildDomainTruth {
    /*
     * Two products, both derived from results/pfam_benchmark/annotations:
     *   human_domain_truth.parquet  — the answer key: every Pfam domain instance on a
     *                                 human protein, with its interval.
     *   <species>_domain_map.parquet — the transfer table: every Pfam domain instance on
     *                                 a target protein, used to label an aligned region.
     * Nothing here depends on any tool, so it runs once and is reused by every arm.
     */
    label 'python'
    publishDir "${params.outdir}/truth", mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    path annotations_dir

    output:
    path "human_domain_truth.parquet", emit: truth
    path "*_domain_map.parquet",       emit: maps
    path "truth_summary.json",         emit: summary

    script:
    """
    build_domain_truth.py \\
        --annotations ${annotations_dir} \\
        --query-species ${params.query_species} \\
        --truth-out   human_domain_truth.parquet \\
        --map-outdir  . \\
        --summary-out truth_summary.json \\
        --split-by         ${params.split_by} \\
        --holdout-fraction ${params.holdout_fraction} \\
        --split-seed       ${params.split_seed}
    """
}

process buildSwissprotTruth {
    /*
     * Same output schema as buildDomainTruth, so the entire scoring path runs against it
     * unchanged. The pfam_id column carries a Swiss-Prot feature type (ACT_SITE,
     * TRANSMEM, ...) rather than a Pfam accession; the name is kept for compatibility.
     */
    label 'python'
    publishDir "${params.outdir}/truth_swissprot", mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple path(sprot_dat), path(annotations_dir)

    output:
    path "human_swissprot_truth.parquet", emit: truth
    path "*_domain_map.parquet",          emit: maps
    path "swissprot_summary.json",        emit: summary

    script:
    """
    build_swissprot_truth.py \\
        --sprot-dat   ${sprot_dat} \\
        --annotations ${annotations_dir} \\
        --truth-out   human_swissprot_truth.parquet \\
        --map-outdir  . \\
        --summary-out swissprot_summary.json
    """
}

process restrictTruthToQueries {
    /*
     * Pfam-N and M-CSA truth are built once from the FULL annotations (`make pfamn-truth`,
     * `make mcsa-truth`), so they cover every human Pfam protein, not the run's queries.
     * Scored as they were, the mini, midi and midi-plus runs divided recall by regions on
     * proteins they never searched: 44_315 Pfam-N regions where midi-plus could find
     * 2_218. This keeps only the proteins in this run's human_pfam_domains.parquet, the
     * rule buildDomainTruth and buildSwissprotTruth already apply to their own truth.
     */
    tag "${label}"
    label 'python'
    publishDir "${params.outdir}/truth_${label}", mode: 'copy'

    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    // Staged under full/ so the output can keep the input's own file name.
    tuple val(label), path(truth, stageAs: 'full/*')
    path annotations_dir

    output:
    tuple val(label), path("${truth.name}"), path("${label}_restrict_summary.json")

    script:
    """
    restrict_truth_to_queries.py \\
        --truth       ${truth} \\
        --annotations ${annotations_dir} \\
        --label       ${label} \\
        --out         ${truth.name} \\
        --summary-out ${label}_restrict_summary.json
    """
}

process domainIdentity {
    /*
     * Percent identity between each human domain instance and the closest same-family
     * domain in the target proteome. This is the twilight-zone axis, and the claim under
     * test lives on it: HP patterning is supposed to survive BELOW the ~30-40% identity
     * where profile methods lose the signal.
     *
     * Deliberately measured with MMseqs2 rather than by any tool being scored, and over
     * the TRUTH pairs rather than over anyone's predictions, so identity is a property of
     * the benchmark rather than of the method. Using a tool's own alignment would let each
     * method define the difficulty of its own test.
     *
     * Emits raw TSV only. Parsing lives in parseIdentity because this container has
     * MMseqs2 and no python -- running polars here exited 127, command not found.
     */
    tag "${species}"
    container 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
    label 'high_cpu'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(query_db), path(target_db)

    output:
    tuple val(species), path("${species}.identity.tsv")

    script:
    """
    set -euo pipefail
    mkdir -p tmp
    # Permissive on purpose: the job is to MEASURE identity for remote pairs, not to decide
    # whether they are homologous -- the shared Pfam family already decided that. A strict
    # search would silently drop the twilight-zone pairs this axis exists for.
    mmseqs search \\
        ${query_db}/db ${target_db}/db result tmp \\
        --threads ${task.cpus} \\
        -s 7.5 -e 10000 --max-seqs 300

    mmseqs convertalis \\
        ${query_db}/db ${target_db}/db result ${species}.identity.tsv \\
        --threads ${task.cpus} \\
        --format-output "query,target,pident,alnlen,evalue"
    """
}

process parseIdentity {
    tag "${species}"
    label 'python'
    publishDir "${params.outdir}/identity", mode: 'copy', pattern: '*.parquet'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(tsv)

    output:
    tuple val(species), path("${species}.domain_identity.parquet")

    script:
    """
    parse_domain_identity.py --hits ${tsv} --out ${species}.domain_identity.parquet
    """
}

process fetchStructures {
    /*
     * Download one species' AlphaFold structures as a SLURM job.
     *
     * This ran on the login node and was SIGKILLed mid-download (exit 137): Sherlock
     * enforces limits there and a multi-GB sustained transfer trips them. One task per
     * species also means a kill costs one proteome rather than the whole set, and the
     * script is resumable so a retry continues instead of restarting.
     *
     * No container. The script needs curl, tar and gzip, which the cluster has natively
     * and the pipeline image does not carry -- adding curl to that image would mean a
     * rebuild and push for a step that needs nothing from it.
     *
     * Writes straight into params.structures and emits only a small manifest. Declaring a
     * 20k-file directory as an output would make Nextflow stage every file, and a
     * directory output under storeDir is the shape that produced recurring "Directory not
     * empty" failures in a sibling pipeline here.
     */
    tag "${species}"
    cpus 2
    memory '8 GB'
    time '24h'
    // A transfer that dies partway is normal on a shared filesystem; resume rather than
    // fail the run, since the script picks up where it stopped.
    errorStrategy 'retry'
    maxRetries 2

    input:
    tuple val(species), path(acc_dir)

    output:
    tuple val(species), path("${species}.fetch.log")

    script:
    """
    set -euo pipefail

    # Sherlock compute nodes have NO outbound internet -- established 2026-08-20 when the
    # ProstT5 weights job hit this same check. So this process cannot work there and the
    # login-node fallback is the real path; the check stays so the failure is instant and
    # named rather than a stall.
    if ! curl --fail --silent --head --max-time 30 "${params.afdb_base}/" >/dev/null 2>&1; then
        echo "no outbound internet from this compute node -- cannot reach ${params.afdb_base}" >&2
        echo "Run the fetch on a login node instead:" >&2
        echo "  PARALLEL=2 bin/fetch_alphafold_structures.sh data/structures data/structures/_accessions ${species}" >&2
        exit 1
    fi

    mkdir -p ${params.structures}
    PARALLEL=${task.cpus} FLAT_CACHE=${params.structures} \\
      ${projectDir}/bin/fetch_alphafold_structures.sh \\
        ${params.structures} ${acc_dir} ${species} 2>&1 | tee ${species}.fetch.log
    """
}

process extractDomainSequences {
    tag "${label}"
    label 'python'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(truth), path(fasta)

    output:
    tuple val(label), path("${label}.domains.fasta")

    script:
    """
    extract_domain_sequences.py \\
        --truth ${truth} --fasta ${fasta} --out ${label}.domains.fasta
    """
}

process proteomeDisorder {
    /*
     * Per-protein disorder predicted from SEQUENCE, as a second opinion on the pLDDT
     * proxy rather than a replacement for it.
     *
     * pLDDT below 50 is a confidence measurement that correlates with disorder, not a
     * disorder measurement. It also drops when AlphaFold merely modelled a protein badly,
     * which usually means a shallow MSA -- and a shallow MSA independently hurts jackhmmer
     * and hhblits. So "accuracy falls with disorder" read off pLDDT alone could partly be
     * an MSA-depth effect hitting several arms at once. metapredict needs no structure and
     * no alignment, so it shares neither confound.
     *
     * Run over EVERY proteome, not just the human query. An earlier version did query-side
     * only, on the reasoning that disorder is a covariate of the scored object and the
     * scored object is the human domain instance. That reasoning is too narrow: a
     * structure-based tool needs a confident structure on BOTH sides of an alignment, so a
     * disordered TARGET defeats foldseek and reseek exactly as thoroughly as a disordered
     * query. "Does a structure-free method still find these when the target is the
     * unmodellable one" is the sharper form of this benchmark's claim, and it cannot be
     * asked from query-side numbers.
     *
     * Cached per proteome under DB_CACHE, because a target's disorder depends only on that
     * target: the midi and full runs share every target entry, and only the human one
     * differs, which is why the human label carries the query-set digest.
     */
    tag "${label}"
    label 'python'
    // Container comes from `withName: proteomeDisorder` in nextflow.config, not from here.
    // A directive in the process body loses to any config selector, and `label 'python'`
    // already binds container = kmerseek_image via withLabel.
    storeDir "${DB_CACHE}/disorder"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(fasta)

    output:
    path "${label}.disorder_metapredict.parquet"

    script:
    def thr = params.metapredict_threshold ? "--threshold ${params.metapredict_threshold}" : ""
    """
    predict_disorder_metapredict.py \\
        --fasta       ${fasta} \\
        ${thr} \\
        --out         ${label}.disorder_metapredict.parquet \\
        --summary-out ${label}.disorder_summary.json

    # Nested inside nothing: this is a single FILE output, so storeDir has no directory to
    # collide with -- see the note on kmerseekIndex for why that distinction matters.
    cat ${label}.disorder_summary.json
    """
}

process humanRegionDisorder {
    /*
     * Disorder averaged over each human DOMAIN, not over the protein that carries it.
     *
     * Deliberately NOT folded into proteomeDisorder, which is storeDir'd per proteome.
     * That entry's name is keyed on the proteome; this table's content also depends on the
     * TRUTH intervals, and an entry whose content depends on something outside its name is
     * silently shared across runs that differ in that thing. Regenerating the answer key
     * would leave a cached entry serving domain disorder for the old intervals, with
     * nothing to notice it. A separate publishDir process re-runs when the truth changes,
     * which is the behaviour this table needs.
     *
     * Cheap enough not to warrant a cache: one metapredict pass over the query FASTA.
     */
    tag "human regions"
    label 'python'
    publishDir "${params.outdir}/truth", mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple path(fasta), path(truth)

    output:
    path "human_domain_disorder.parquet", emit: regions
    path "human_domain_disorder.json",    emit: summary

    script:
    def thr = params.metapredict_threshold ? "--threshold ${params.metapredict_threshold}" : ""
    """
    predict_disorder_metapredict.py \\
        --fasta       ${fasta} \\
        ${thr} \\
        --out         per_protein_discarded.parquet \\
        --domains     ${truth} \\
        --domains-out human_domain_disorder.parquet \\
        --summary-out human_domain_disorder.json

    cat human_domain_disorder.json
    """
}


process buildQueryCovariates {
    /*
     * Per-query-protein biology: HGNC gene group, dN/dS, mean pLDDT, disorder fraction.
     * pLDDT and its disorder proxy are parsed from the same AlphaFold .cif files the
     * Foldseek arm already stages, so this costs no extra download.
     */
    label 'python'
    publishDir "${params.outdir}/truth", mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple path(truth), path(hgnc), path(omega), path(structures), path(disorder),
          path(query_sets)

    output:
    path "human_query_covariates.parquet", emit: covariates
    path "covariates_summary.json",        emit: summary
    // Absent when the run has no structures, which is why it is optional rather than a
    // sentinel: nothing downstream stages it, it is read from the published directory.
    path "human_domain_plddt.parquet",     emit: region_plddt, optional: true

    script:
    def hgnc_arg   = hgnc.name   == 'NO_HGNC'   ? "" : "--hgnc ${hgnc}"
    def omega_arg  = omega.name  == 'NO_OMEGA'  ? "" : "--omega ${omega}"
    def struct_arg = structures.name == 'NO_STRUCTURES' ? "" : "--structures ${structures}"
    def mobidb_arg = params.mobidb_cache ? "--mobidb ${params.mobidb_cache}" : ""
    def mpred_arg  = disorder.name == 'NO_DISORDER' ? "" : "--metapredict ${disorder}"
    // Which bucket of the query set each protein came from. Present whenever
    // make_mini_testset.py wrote it next to the annotations; absent for a run built before
    // it existed, and for the full-proteome run where every query is the same bucket.
    def qsets_arg  = query_sets.name == 'NO_QUERY_SETS' ? "" : "--query-sets ${query_sets}"
    // Per-domain pLDDT needs the residue track, so it rides along only when there are
    // structures to read it from.
    def regions_arg = structures.name == 'NO_STRUCTURES' ? "" : "--domains-out human_domain_plddt.parquet"
    """
    build_query_covariates.py \\
        --truth       ${truth} \\
        ${hgnc_arg} ${omega_arg} ${struct_arg} ${mobidb_arg} ${mpred_arg} ${qsets_arg} \\
        ${regions_arg} \\
        --out         human_query_covariates.parquet \\
        --summary-out covariates_summary.json
    """
}

// ===========================================================================
// KMERSEEK — index per (species, alphabet, ksize, low-complexity), then search
// ===========================================================================

process kmerseekIndex {
    /*
     * Build the RocksDB index for one target proteome under one alphabet/ksize/
     * low-complexity setting, and KEEP it under storeDir.
     *
     * This was fused with the search until 2026-08-25, specifically so the index never
     * became a declared output: it was built in the work dir, used once, and deleted
     * before the task exited, which bounded steady-state disk at (maxForks x one index)
     * rather than the whole matrix. An earlier all-vs-all run had died with "No space
     * left on device" doing it the other way, and that failure mode has not gone away --
     * see the disk note below.
     *
     * What changed is that there are now two runs over the same targets. The index
     * depends only on the TARGET proteome, so run-midi (964 chr6 queries) and the full
     * run (19_696 queries) build byte-identical indexes for all 3294 combos. Fused, the
     * full run rebuilds every one of them. Split, with storeDir on DB_CACHE rather than
     * outdir, the full run inherits the whole set and pays only for search.
     *
     * DISK: ~3294 indexes. Measured write volume was a 2.1 GB median per fused task, so
     * budget multiple TB on $SCRATCH and check `df` before launching the full run.
     * `make clean-indexes` drops the cache once the last run over these targets is done.
     *
     * ONE output, and it is the directory. The spectrum, the log and the timing record
     * live INSIDE it. A sibling file next to a directory output under storeDir is the
     * exact shape that produced this repo's recurring "Directory not empty" failure,
     * twice.
     *
     * The timing record is written by the task itself rather than left to the Nextflow
     * trace. A storeDir hit executes NO task, so Nextflow writes no trace row for it, and
     * with 3294 indexes cached in DB_CACHE the hit is the normal case from now on -- the
     * arm would be permanently unmeasured. Nesting the record inside the directory means
     * the measurement is cached alongside the thing it describes. kmerseekSearch carries
     * it back out; see the timings output there.
     *
     * DO NOT "optimise" this further by indexing human once and searching the species
     * against it. It looks like the same win -- 366 index builds instead of 3294 -- but
     * those arms cache a database used in the SAME direction every time, and this one
     * cannot be. kmerseek computes regions on the QUERY side. Making human the target
     * moves the scored interval onto the species protein, and human survives only as
     * transfer coordinates: the side that picks WHICH Pfam domain to transfer, not the
     * side that gets scored. The benchmark's unit is the human domain interval, so that
     * swap answers "what does the mouse region look like" instead of "did the tool find
     * titin's Ig domain". Rejected deliberately on 2026-08-24, not overlooked.
     */
    tag "${species}_${label}_k${ksize}_lc${lowcomp}"
    // Dynamic, and reading the task's own input rather than a param. An alphabet that
    // needs a newer kmerseek build gets one without moving every other process onto it.
    // nextflow.config deliberately sets no container for these two: a config selector
    // beats a process directive, so a `container = params.kmerseek_image` there would
    // silently put every task back on one image and this line would never be consulted.
    container { image }
    storeDir KMERSEEK_INDEX_CACHE

    // Index sizing only. Building the index does not care which alphabet or ksize it is
    // -- 1_500 measured tasks peaked at 7.00 GB and tracked the proteome alone -- so this
    // must NOT use kmerseekSearchMemory, which would put a search-sized ask on every one.
    //
    // The exception is an index with an extension fit (ka set): the fit searches
    // --ka-queries of the target's sequences against the index just built, so the task
    // needs a search's memory as well, and gets the larger of the two.
    memory {
        def m = kmerseekIndexMemory(species_fasta.size(), task.attempt)
        def s = ka ? kmerseekSearchMemory(label, ksize, species_fasta.size(), task.attempt) : m
        s > m ? s : m
    }
    // Retries cluster kills only -- the signal range plus the no-exit-code sentinel, see
    // retryOnKill. Do NOT widen this to exit 1 to catch the
    // "Directory not empty" unstage failure -- that was measured on 2026-08-27 and it does
    // not work. Nextflow reads the store when it CREATES a task and caches that decision
    // on the task itself, so a retry does not re-check: attempts 2 and 3 re-ran the whole
    // index build and died on the identical mv. Retrying exit 1 here would turn one wasted
    // index build into three and still fail the run, while also retrying the genuine
    // errors that exit 1 otherwise means.
    //
    // `stageOutMode 'copy'` was measured the same day and is worse than the disease. It
    // does apply to storeDir, and it does make the run go green, because it swaps the
    // rename for `cp -fRL`, which MERGES into the existing directory instead of failing.
    // Two independent index builds are not guaranteed byte-identical, so the merged entry
    // is neither one: in the test, CURRENT came from the second build and the SST files
    // from both. A RocksDB whose manifest and data files come from different builds is
    // corrupt, and the run reports success. Worse still, the merge writes into an entry a
    // concurrent kmerseekSearch may be reading. A loud failure is the better outcome.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    // ka is the extension penalty C as a string, '' for an index without a fit; see
    // params.kmerseek_extend.
    tuple val(species), path(species_fasta), val(cli_flag), val(label), val(ksize),
          val(lowcomp), val(image), val(ka)

    output:
    path "${species}.${label}.k${ksize}.lc${lowcomp}${FitCache.indexSuffix(ka, ka ? extendXdrop(ka) : '', kaQueries(label, ksize), image)}.kmerseek.rocksdb"

    script:
    def slug      = "${label}.k${ksize}.lc${lowcomp}"
    def index_dir = "${species}.${slug}${FitCache.indexSuffix(ka, ka ? extendXdrop(ka) : '', kaQueries(label, ksize), image)}.kmerseek.rocksdb"
    def spectrum  = "spectrum.${species}.${slug}.csv.gz"
    // The new CLI treats --remove-low-complexity as a presence-only index flag. Search
    // inherits the index setting when the option is omitted, so false emits nothing and
    // true emits the flag without a value.
    def lc_flag   = lowcomp ? "--remove-low-complexity" : ""
    def timing    = "timing.jsonl"
    // The Karlin-Altschul fit the extended search reads, stored in the index. Its score
    // histogram goes into the index too, so a refused fit can be looked at afterwards.
    def ka_flags  = ka ? "--extend-mismatch-penalty ${ka} --extend-xdrop ${extendXdrop(ka)} " +
                         "--ka-queries ${kaQueries(label, ksize)} " +
                         "--ka-survival-out ${index_dir}/ka_survival.C${ka}.csv"
                       : (params.kmerseek_exact_flags ? "--ka-queries 0" : "")
    """
    set -euo pipefail
    ${KMERSEEK_TIMER_SH}

    _task_t0=\$(_now_ms)

    echo "=== Index: ${species} ${cli_flag} k=${ksize} lc=${lowcomp} ===" | tee index.log
    echo "Start: \$(date '+%Y-%m-%d %H:%M:%S')" | tee -a index.log

    # --kmer-stats-out writes the k-mer frequency spectrum for this proteome under this
    # alphabet/ksize/low-complexity setting. Kept as a first-class output: the spectra are
    # what show WHY an alphabet behaves as it does, and the with/without low-complexity
    # pair is only interpretable if both spectra exist.
    _cmd_t0=\$(_now_ms)
    kmerseek index \\
        --alphabet ${cli_flag} \\
        --ksize    ${ksize} \\
        --input    ${species_fasta} \\
        --output   ${index_dir} ${prSameFlag()} \\
        ${lc_flag} \\
        --kmer-stats-out ${spectrum} \\
        ${ka_flags} \\
        2>&1 | tee -a index.log
    _cmd_s=\$(_elapsed_s \$_cmd_t0)

    echo "End: \$(date '+%Y-%m-%d %H:%M:%S')" | tee -a index.log
    echo "index size: \$(du -sh ${index_dir} | cut -f1)" | tee -a index.log

    # command_s is the `kmerseek index` invocation alone; realtime_s is the whole task, so
    # it is the figure comparable to a Nextflow trace row for any other process.
    printf '{"process":"kmerseekIndex","tag":"%s","cpus":%s,"realtime_s":%s,"command_s":%s,"n_queries_all":null}\\n' \\
        "${species}_${label}_k${ksize}_lc${lowcomp}" "${task.cpus}" \\
        "\$(_elapsed_s \$_task_t0)" "\$_cmd_s" > ${timing}

    # Nested inside the index directory, not emitted alongside it -- see the storeDir note
    # above. kmerseek reads only the RocksDB files it wrote, so these are inert here.
    touch ${spectrum}
    mv ${spectrum} index.log ${timing} ${index_dir}/
    """
}

process kmerseekSearch {
    /*
     * Search human against one stored target index. Emits the region table the benchmark
     * scores, plus the spectrum carried out of the index directory so downstream plotting
     * does not have to reach inside a storeDir path.
     *
     * target_bytes is the TARGET proteome's FASTA size, passed as a value rather than
     * measured from the staged index: the index arrives as a directory symlink, and
     * .size() on a directory returns the dirent size, not the tree. Sizing memory off
     * that silently gave every search the floor allocation.
     *
     * The timings output is how this arm gets a throughput number at all. A storeDir hit
     * runs no task and so leaves no Nextflow trace row, which is why kmerseek was blank in
     * the report's speed sections while every publishDir baseline was populated. Writing
     * the measurement into the store means it is served back on the hit, exactly like the
     * regions parquet it describes, and `-entry report` reads the same files.
     *
     * `optional: true` on that output is load-bearing, not defensive. storeDir decides
     * "already done" by checking the declared outputs exist in the store, so a mandatory
     * third output would miss on every one of the 3294 entries written before this
     * existed and re-run the entire sweep to recover a timing number. Optional lets those
     * entries keep hitting; they simply have no record, which the report reports as a gap
     * rather than as a zero.
     */
    tag "${species}_${label}_k${ksize}_lc${lowcomp}"
    // Dynamic, and reading the task's own input rather than a param. An alphabet that
    // needs a newer kmerseek build gets one without moving every other process onto it.
    // nextflow.config deliberately sets no container for these two: a config selector
    // beats a process directive, so a `container = params.kmerseek_image` there would
    // silently put every task back on one image and this line would never be consulted.
    container { image }
    storeDir "${params.outdir}/kmerseek"

    memory { kmerseekSearchMemory(label, ksize, target_bytes, task.attempt) }
    // Retry cluster kills, ignore a kill that has used up its retries, stop on anything
    // else (see retryOnKillElseIgnore). Ignoring a kill is safe only because the script
    // below re-raises kmerseek's own signal exit instead of storing it as a no-hit result:
    // an ignored task writes nothing to the store, so the arm is absent from scoring rather
    // than present as a zero, and -resume runs it again. A stored empty result is the
    // dangerous case, and this project has produced it twice -- 17 combos that silently
    // searched ~1000 of 19,696 queries and looked like misses, then 178 OOM kills stored as
    // empty region files on the 2026-09-10 run.
    errorStrategy { retryOnKillElseIgnore(task) }
    maxRetries 2

    input:
    tuple val(species), val(cli_flag), val(label), val(ksize), val(lowcomp),
          val(target_bytes), path(index_dir), path(human_fasta), val(image), val(ka)

    output:
    path "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}.regions.parquet",  emit: regions
    path "spectrum.${species}.${label}.k${ksize}.lc${lowcomp}.csv.gz",           emit: spectrum
    path "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}.timings.jsonl",
         optional: true, emit: timing
    path "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}.search-settings.json",
         optional: true

    script:
    def slug      = "${label}.k${ksize}.lc${lowcomp}"
    def out_zst   = "${params.query_species}_vs_${species}.${slug}.regions.csv.zst"
    def out_pq    = "${params.query_species}_vs_${species}.${slug}.regions.parquet"
    def log_file  = "${params.query_species}_vs_${species}.${slug}.log"
    def spectrum  = "spectrum.${species}.${slug}.csv.gz"
    def timings   = "${params.query_species}_vs_${species}.${slug}.timings.jsonl"
    def lc_flag   = lowcomp ? "--remove-low-complexity" : ""
    // Ungapped extension with the fit stored in the index; --ka-queries 0 refuses to
    // search rather than refit when that fit is missing. See params.kmerseek_extend.
    def ext_flags = ka ? "--extend-mismatch-penalty ${ka} --extend-xdrop ${extendXdrop(ka)} " +
                         "--ka-queries 0" : ""
    // Its own variable: the script below reads a non-empty ext_flags as "extension is on".
    def exact_flag = (!ka && params.kmerseek_exact_flags) ? "--extend-mismatch-penalty 0" : ""
    def search_settings = FitCache.json(FitCache.searchSettings(index_dir.name,
        params.threshold, params.min_shared_kmers, params.max_query_pvalue, params.min_region_score))
    """
    set -euo pipefail
    ${KMERSEEK_TIMER_SH}

    _task_t0=\$(_now_ms)

    echo "=== Search: ${params.query_species} vs ${species} (${cli_flag} k=${ksize} lc=${lowcomp}) ===" | tee ${log_file}
    echo "Start: \$(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${log_file}

    # Carried out of the index directory rather than rebuilt: the spectrum is a property of
    # the target proteome under this alphabet/ksize, which is exactly what kmerseekIndex
    # already computed and stored.
    cp ${index_dir}/${spectrum} ${spectrum} 2>/dev/null || touch ${spectrum}

    # The index's own timing record, carried out of the store the same way. An index built
    # before this record existed simply has none, so the report shows the search cost with
    # no index cost beside it rather than failing.
    cp ${index_dir}/timing.jsonl ${timings} 2>/dev/null || : > ${timings}

    # n_queries_all: every sequence in the FASTA handed to kmerseek, NOT n_queries_ref,
    # the FoldSeek-intersected subset. Recorded for provenance only -- the report divides
    # by its own query count so kmerseek and the baselines are over the same denominator,
    # and this is what catches the case where they are not.
    n_queries=\$(grep -c '^>' ${human_fasta} || true)
    n_queries=\${n_queries:-0}

    # --min-region-score is OR'd with --max-query-pvalue inside kmerseek, so this keeps
    # sub-protein domain hits whose whole-query p-value is unimpressive. Do not "tighten"
    # this by also lowering --max-query-pvalue expecting fewer rows; the OR means the
    # looser of the two governs.
    set +e
    fit_refused=false
    _cmd_t0=\$(_now_ms)
    kmerseek search \\
        --alphabet ${cli_flag} \\
        --ksize    ${ksize} \\
        --query    ${human_fasta} \\
        --target   ${index_dir} \\
        ${lc_flag} \\
        --threshold         ${params.threshold} \\
        --min-shared-kmers  ${params.min_shared_kmers} \\
        --max-query-pvalue  ${params.max_query_pvalue} \\
        --min-region-score  ${params.min_region_score} \\
        ${ext_flags} ${exact_flag} ${prSameFlag()} \\
        2>> ${log_file} \\
        | zstd -T2 -o ${out_zst}
    rc=(\${PIPESTATUS[@]})

    # An extended search against an index whose Karlin-Altschul fit was refused at build
    # time (too few score bins; see the index's ka_survival CSV) exits 1 before searching.
    # Stored as it stands, that is an empty region file that reads as "found nothing". It
    # is searched again without the extension instead: exact regions, mean IDF intact,
    # region_evalue inf, so the arm is present and simply has no E-value ranking. The
    # refusal is written into the log and the timings record so it can be counted.
    if [ -n "${ext_flags}" ] && [ "\${rc[0]}" -ne 0 ] && grep -q 'no Karlin-Altschul fit' ${log_file}; then
        echo "extension fit refused for this index: searching again without extension" | tee -a ${log_file}
        kmerseek search \\
            --alphabet ${cli_flag} \\
            --ksize    ${ksize} \\
            --query    ${human_fasta} \\
            --target   ${index_dir} \\
            ${lc_flag} \\
            --threshold         ${params.threshold} \\
            --min-shared-kmers  ${params.min_shared_kmers} \\
            --max-query-pvalue  ${params.max_query_pvalue} \\
            --min-region-score  ${params.min_region_score} ${prSameFlag()} \\
            2>> ${log_file} \\
            | zstd -T2 -f -o ${out_zst}
        rc=(\${PIPESTATUS[@]})
        fit_refused=true
    fi
    _cmd_s=\$(_elapsed_s \$_cmd_t0)
    set -e

    # kmerseek's own nonzero exit stays tolerated, with one exception: a combo that finds
    # nothing is a real result, a search that died by signal is not. 128..143 is how bash
    # reports a signal death, and 137 is the cgroup OOM killer. The killer takes the
    # kmerseek process, the shell survives, and until this check the shell went on to
    # write an empty parquet into storeDir, where it counted as done and nothing would ever
    # re-run it: 178 of the 227 empty region files on the 2026-09-10 run were exit 137.
    # Re-raising the same status lets errorStrategy see the kill and double the memory.
    if [ "\${rc[0]}" -ge 128 ] && [ "\${rc[0]}" -le 143 ]; then
        echo "kmerseek search died by signal (exit \${rc[0]}); not a no-hit result" >&2
        # The marker is what errorStrategy reads when Nextflow records this exit as 1.
        touch ${KMERSEEK_KILL_MARKER}
        exit "\${rc[0]}"
    fi
    # zstd's nonzero exit is NOT tolerated either. It used to share the `|| true`, so
    # "cannot write block: Cannot allocate memory" left a truncated .zst that polars read as
    # far as it could before dying on "incomplete frame" -- a memory failure surfacing as a
    # parquet error two steps later. Re-raise it as a signal so the retry ladder doubles
    # the allocation.
    if [ "\${rc[1]}" -ne 0 ]; then
        echo "zstd exited \${rc[1]}: the region stream is truncated, not a short result" >&2
        touch ${KMERSEEK_KILL_MARKER}
        exit 137
    fi
    if [ "\${rc[0]}" -ne 0 ]; then
        if [ "${params.cross_species}" = true ]; then
            echo "cross-species search failed: refusing to cache a no-hit result" >&2
            exit \${rc[0]}
        fi
        echo "note: kmerseek search exited \${rc[0]}; treating as a no-hit result" >&2
    fi

    touch ${out_zst}
    echo "End: \$(date '+%Y-%m-%d %H:%M:%S')" | tee -a ${log_file}
    echo "regions csv.zst: \$(du -sh ${out_zst} | cut -f1)" | tee -a ${log_file}

    # Straight to parquet, dropping columns no downstream step reads. Both formats kept
    # around for 3294 result files is the disk blow-up this design avoids.
    # Test the DECOMPRESSED stream, not the file size. zstd emits a 13-byte frame header
    # for empty input, so [ -s file ] is true for a search that found nothing and polars
    # then dies with NoDataError. A combo finding zero matches is a real result -- at
    # protein k=10 across 2000 MYA it is the expected one -- and must not fail the run.
    if [ -n "\$(zstd -dc ${out_zst} | head -c 1)" ]; then
        python3 - << 'PYEOF'
import polars as pl
DROP = ["query_md5", "target_md5", "region_subseq", "target_subseq", "moltype_seq"]
try:
    lf = pl.scan_csv("${out_zst}", ignore_errors=True)
    cols = [c for c in lf.collect_schema().names() if c not in DROP]
    lf.select(cols).sink_parquet("${out_pq}", compression="zstd", compression_level=9)
except pl.exceptions.NoDataError:
    # Header-only or otherwise contentless; same meaning as the empty branch below.
    open("${out_pq}", "wb").close()
PYEOF
    else
        touch ${out_pq}
    fi
    if [ "${params.cross_species}" = true ] && [ ! -s ${out_pq} ]; then
        write_empty_regions.py ${out_pq}
    fi
    rm -f ${out_zst}

    echo "regions parquet: \$(du -sh ${out_pq} | cut -f1)" | tee -a ${log_file}

    # realtime_s covers the whole task, csv-to-parquet included, because that is what a
    # Nextflow trace row covers for every baseline -- foldseekSearch's realtime includes
    # its own output normalisation too. Matching the definition is the point: the report
    # divides this by the query count to get queries/s and puts it on the same axis as
    # foldseek's 17.1 and prostt5's 14.4. command_s is the `kmerseek search` invocation
    # alone, kept for attributing the difference rather than for the headline number.
    printf '{"process":"kmerseekSearch","tag":"%s","cpus":%s,"realtime_s":%s,"command_s":%s,"n_queries_all":%s,"extension_fit_refused":%s}\\n' \\
        "${species}_${label}_k${ksize}_lc${lowcomp}" "${task.cpus}" \\
        "\$(_elapsed_s \$_task_t0)" "\$_cmd_s" "\$n_queries" "\$fit_refused" >> ${timings}
    if [ -n "${ext_flags}" ]; then
        cat > ${params.query_species}_vs_${species}.${slug}.search-settings.json <<'SEARCH_SETTINGS_EOF'
${search_settings}
SEARCH_SETTINGS_EOF
    fi
    """
}

process encodeFastaPartition {
    /*
     * Rewrite one proteome under one 2-letter partition (bin/encode_partition.py) for
     * `-entry randomAlphabets`. Stored beside the other per-proteome databases, so the ten
     * random partitions are encoded once per proteome however often the entry is rerun.
     * One output file, so storeDir has nothing to trip on.
     */
    tag "${label}_${name}"
    container params.kmerseek_image
    storeDir "${DB_CACHE}/encoded_fasta"
    cpus 1
    memory '2 GB'
    time '1h'
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(fasta), val(name), path(partition)

    output:
    path "${label}.${name}.fasta"

    script:
    """
    encode_partition.py --partition ${partition} --input ${fasta} --output ${label}.${name}.fasta
    """
}

// Penalties are spelled by penaltyString, defined above with the kmerseek_extend helpers:
// the same string names the stored fit, the file name and the command-line value.
def extendPenalties = { ->
    params.extra_encoded_penalties.toString().tokenize(',')*.trim().findAll { it }
        .collect { penaltyString(it as double) }.unique()
}
def extraEncodedXdrop = { String c ->
    penaltyString((params.extra_encoded_xdrop_per_penalty as double) * (c as double))
}

// Index memory for an index that carries Karlin-Altschul fits. The fit is a search of
// --ka-queries target sequences against the index just built, and at 2 letters it, not
// the build, sets the peak: 44 GB for 2-letter k19 at 500 queries in the dark-set
// ladder-0.4 run (2026-09-20), falling by half every 2.5 keyspace bits. The dark set's
// model, 300 x 2^(-(bits - 12) / 2.5) GB at 500 queries, with its 1.4 headroom, and never
// below what kmerseekIndex asks for the same proteome.
def kmerseekExtendIndexMemory = { targetBytes, label, ksize, attempt ->
    double bits = keyspaceBits(label, ksize)
    double fitGb = 300.0d * Math.pow(2.0d, -(bits - 12.0d) / 2.5d) *
                   ((params.extra_encoded_ka_queries as double) / 500.0d)
    def plain = kmerseekIndexMemory(targetBytes, 1)
    long mb = Math.max(plain.toMega(), (long) (1.4d * fitGb * 1024L))
    MemoryUnit.of("${mb} MB") * attempt
}

process kmerseekExtendIndex {
    /*
     * kmerseekIndex for `-entry randomAlphabets`, under kmerseek 0.4, with one
     * Karlin-Altschul fit stored per extension penalty: `kmerseek index` fits the first,
     * `kmerseek calibrate` adds the rest. The histogram each fit was read from is kept in
     * the index as ka_survival.C<penalty>.csv, fitted or refused.
     *
     * Its own store, <index cache>/ka_fit, so an exact-only index of the same name that
     * another run builds can never be mistaken for one that has the fits.
     *
     * Files read-only after the build, the directory itself left writable so the storeDir
     * rename still works (see the dark set's kmerseekIndex, 2026-09-17 and 2026-09-19).
     */
    tag "${species}_${label}_k${ksize}"
    container params.kmerseek_image
    storeDir "${KMERSEEK_INDEX_CACHE}/ka_fit"
    cpus 8
    memory { kmerseekExtendIndexMemory(species_fasta.size(), label, ksize, task.attempt) }
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(species_fasta), val(cli_flag), val(label), val(ksize)

    output:
    path "${species}.${label}.k${ksize}.lcfalse.kmerseek.rocksdb"

    script:
    def idx  = "${species}.${label}.k${ksize}.lcfalse.kmerseek.rocksdb"
    def pens = extendPenalties()
    def nq   = params.extra_encoded_ka_queries
    def more = pens.drop(1).collect { c ->
        "kmerseek calibrate --target ${idx} ${prSameFlag()} --extend-mismatch-penalty ${c} " +
        "--extend-xdrop ${extraEncodedXdrop(c)} --ka-queries ${nq} " +
        "--ka-survival-out ${idx}/ka_survival.C${c}.csv 2>&1 | tee -a index.log"
    }.join('\n    ')
    """
    set -euo pipefail
    kmerseek index \\
        --alphabet ${cli_flag} --ksize ${ksize} \\
        --input  ${species_fasta} --output ${idx} ${prSameFlag()} \\
        --extend-mismatch-penalty ${pens[0]} --extend-xdrop ${extraEncodedXdrop(pens[0])} \\
        --ka-queries ${nq} --ka-survival-out ${idx}/ka_survival.C${pens[0]}.csv \\
        --kmer-stats-out ${idx}/spectrum.csv.gz 2>&1 | tee index.log
    ${more}
    mv index.log ${idx}/
    chmod -R a-w ${idx}
    chmod u+w ${idx}
    """
}

process kmerseekExtendSearch {
    /*
     * kmerseekSearch for `-entry randomAlphabets`, under kmerseek 0.4: the same four
     * filters, plus extension at one penalty, chaining, and region_evalue from the fit
     * stored in the index (--ka-queries 0, so a missing fit refuses rather than refits).
     *
     * A refused fit is not a no-hit result. The search exits with "no Karlin-Altschul
     * fit"; this task then exits 3, errorStrategy ignores it, and nothing is stored, so
     * that arm is absent from scoring rather than present as a zero. The run log names it.
     */
    tag "${species}_${label}_k${ksize}_C${penalty}"
    container params.kmerseek_image
    storeDir "${params.outdir}/kmerseek"
    memory { kmerseekSearchMemory(label, ksize, target_bytes, task.attempt) }
    errorStrategy { task.exitStatus == 3 ? 'ignore' : retryOnKillElseIgnore(task) }
    maxRetries 2

    input:
    tuple val(species), val(cli_flag), val(label), val(ksize), val(penalty),
          val(target_bytes), path(index_dir), path(human_fasta)

    output:
    path "human_vs_${species}.${label}.k${ksize}.lcfalse.extend-c${penalty}.regions.parquet"

    script:
    def slug   = "human_vs_${species}.${label}.k${ksize}.lcfalse.extend-c${penalty}"
    """
    set -euo pipefail
    set +e
    kmerseek search \\
        --alphabet ${cli_flag} --ksize ${ksize} \\
        --query  ${human_fasta} --target ${index_dir} ${prSameFlag()} \\
        --extend-mismatch-penalty ${penalty} --extend-xdrop ${extraEncodedXdrop(penalty)} \\
        --ka-queries 0 \\
        --chain-max-gap ${params.extra_encoded_chain_max_gap} \\
        --chain-max-shift ${params.extra_encoded_chain_max_shift} \\
        --threshold         ${params.threshold} \\
        --min-shared-kmers  ${params.min_shared_kmers} \\
        --max-query-pvalue  ${params.max_query_pvalue} \\
        --min-region-score  ${params.min_region_score} \\
        2> ${slug}.log \\
        | zstd -T2 -o ${slug}.regions.csv.zst
    rc=(\${PIPESTATUS[@]})
    set -e
    if [ "\${rc[0]}" -ne 0 ] && grep -q "no Karlin-Altschul fit" ${slug}.log; then
        grep -m1 "no Karlin-Altschul fit" ${slug}.log >&2
        exit 3
    fi
    # A signal death is a kill, not a result: re-raise it so the retry doubles memory.
    # The marker is what errorStrategy reads when Nextflow records this exit as 1.
    if [ "\${rc[0]}" -ge 128 ] && [ "\${rc[0]}" -le 143 ]; then
        touch ${KMERSEEK_KILL_MARKER}
        exit "\${rc[0]}"
    fi
    [ "\${rc[0]}" -eq 0 ] && [ "\${rc[1]}" -eq 0 ] || { cat ${slug}.log >&2; exit 1; }

    if [ -n "\$(zstd -dc ${slug}.regions.csv.zst | head -c 1)" ]; then
        python3 - << 'PYEOF'
import polars as pl
DROP = ["query_md5", "target_md5", "region_subseq", "target_subseq", "moltype_seq"]
lf = pl.scan_csv("${slug}.regions.csv.zst", ignore_errors=True)
cols = [c for c in lf.collect_schema().names() if c not in DROP]
lf.select(cols).sink_parquet("${slug}.regions.parquet", compression="zstd", compression_level=9)
PYEOF
    else
        touch ${slug}.regions.parquet
    fi
    rm -f ${slug}.regions.csv.zst
    """
}

// ===========================================================================
// BASELINES — every one emits the same normalized 8-column TSV:
//   query, target, qstart, qend, tstart, tend, score, evalue
// Query/target intervals are both required: the target interval selects which Pfam
// domain gets transferred, the query interval is what gets scored.
// ===========================================================================

// Target FASTA size (MB) by species label, and the query count, filled where pair_ch is
// built (the real paths are known there; a staged path inside a directive is not openable).
def HMMER_SIZES = java.util.Collections.synchronizedMap([:])
def hmmerHours = { String tool, String species ->
    def rates = params.hmmer_hours_per_mb_per_1k_queries.toString().tokenize(',')
        .collectEntries { def kv = it.trim().tokenize(':'); [(kv[0]): kv[1] as double] }
    double mb = (HMMER_SIZES[species] ?: 0) as double
    double nq = (HMMER_SIZES['__queries__'] ?: 1000) as double
    (params.hmmer_time_headroom as double) * (rates[tool] ?: 0.0d) * mb * nq / 1000.0d
}

process phmmerSearch {
    tag "human_vs_${species}"
    ext hours: { hmmerHours('phmmer', species) }
    container 'quay.io/biocontainers/hmmer@sha256:7a2b317b8d2fd3650b4924a8482cddeb940d4a0746c6a1501ff03ac1b7439e0c'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/hmmer3_phmmer", mode: 'copy', pattern: '*.tsv.gz'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(species_fasta), path(human_fasta)

    output:
    tuple val(species), val("hmmer3_phmmer"), val("default"),
          path("human_vs_${species}.hmmer3_phmmer.tsv.gz")

    script:
    // domtblout: \$4 query, \$1 target, \$16/\$17 hmm (= query profile) coords,
    // \$20/\$21 env (= target sequence) coords, \$14 domain bitscore, \$13 i-Evalue.
    """
    set -euo pipefail
    phmmer \\
        --domtblout /dev/stdout \\
        --tblout /dev/null \\
        -o /dev/stderr \\
        --noali \\
        -E ${params.evalue_report} \\
        ${params.hmmer_extra_flags} \\
        --cpu ${task.cpus} \\
        ${human_fasta} ${species_fasta} \\
    | grep -v '^#' \\
    | awk 'NF >= 22 {print \$4 "\\t" \$1 "\\t" \$16 "\\t" \$17 "\\t" \$20 "\\t" \$21 "\\t" \$14 "\\t" \$13}' \\
    | gzip -c > human_vs_${species}.hmmer3_phmmer.tsv.gz
    """
}

process jackhmmerSearch {
    tag "human_vs_${species}"
    ext hours: { hmmerHours('jackhmmer', species) }
    container 'quay.io/biocontainers/hmmer@sha256:7a2b317b8d2fd3650b4924a8482cddeb940d4a0746c6a1501ff03ac1b7439e0c'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/hmmer3_jackhmmer", mode: 'copy', pattern: '*.tsv.gz'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(species_fasta), path(human_fasta)

    output:
    tuple val(species), val("hmmer3_jackhmmer"), val("n${params.jackhmmer_iterations}"),
          path("human_vs_${species}.hmmer3_jackhmmer.tsv.gz")

    script:
    // jackhmmer iterates the query profile against the target proteome. --domtblout holds
    // the FINAL iteration only, which is what should be scored -- the intermediate
    // iterations are the search getting there, not its answer.
    """
    set -euo pipefail
    jackhmmer \\
        -N ${params.jackhmmer_iterations} \\
        --domtblout /dev/stdout \\
        --tblout /dev/null \\
        -o /dev/stderr \\
        --noali \\
        -E ${params.evalue_report} \\
        ${params.hmmer_extra_flags} \\
        --cpu ${task.cpus} \\
        ${human_fasta} ${species_fasta} \\
    | grep -v '^#' \\
    | awk 'NF >= 22 {print \$4 "\\t" \$1 "\\t" \$16 "\\t" \$17 "\\t" \$20 "\\t" \$21 "\\t" \$14 "\\t" \$13}' \\
    | gzip -c > human_vs_${species}.hmmer3_jackhmmer.tsv.gz
    """
}

process mmseqsDb {
    /*
     * One MMseqs2 database per FASTA, cached. easy-search rebuilt the human query database
     * in every task: 18 times for mmseqs2Search (2 variants x 9 species) and 9 more for
     * domainIdentity. Each pass is cheap -- createdb on a FASTA is seconds, not the minutes
     * ProstT5 costs -- but the two search variants can share one database for free.
     *
     * Generic on label so the proteome FASTAs and the domain FASTAs both use it; labels
     * must therefore be distinct across callers (human vs human_domains).
     */
    tag "${label}"
    container 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
    label 'high_cpu'
    storeDir "${DB_CACHE}/mmseqs_db"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(fasta)

    output:
    path "${label}_mmdb"

    script:
    """
    set -euo pipefail
    mkdir -p ${label}_mmdb
    mmseqs createdb ${fasta} ${label}_mmdb/db
    """
}

process mmseqsDomainDb {
    /*
     * One MMseqs2 database per FASTA, cached. easy-search rebuilt the human query database
     * in every task: 18 times for mmseqs2Search (2 variants x 9 species) and 9 more for
     * domainIdentity. Each pass is cheap -- createdb on a FASTA is seconds, not the minutes
     * ProstT5 costs -- but the two search variants can share one database for free.
     *
     * A near-copy of mmseqsDb rather than a second call to it: DSL2 allows a process to be
     * invoked once per workflow, and aliasing needs it to live in an included module. Kept
     * separate so the domain DBs get their own storeDir too -- different FASTAs, and they
     * should not share a cache namespace with the proteome databases.
     */
    tag "${label}"
    container 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
    label 'high_cpu'
    storeDir "${params.outdir}/mmseqs_domain_db"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(fasta)

    output:
    path "${label}_mmdb"

    script:
    """
    set -euo pipefail
    mkdir -p ${label}_mmdb
    mmseqs createdb ${fasta} ${label}_mmdb/db
    """
}

process mmseqsPaddedDb {
    /*
     * The GPU-layout copy of a target database. Separate from mmseqsDb rather than an
     * option on it, because the plain database is the INPUT to the padding pass and both
     * copies have to survive: the CPU arm reads the plain one and a rerun would otherwise
     * have to go back to the FASTA. Measured on the yeast proteome the padded copy is
     * 4_100_850 bytes against the plain 4_106_532, so the cost is one extra copy of the
     * database, not a multiple of it.
     *
     * Only target proteomes are padded. The query side is read unpadded by the GPU
     * prefilter, so the human entry never reaches this process and the HUMAN_LABEL digest
     * convention needs nothing here -- but the label passes through untouched, so a
     * digest-keyed label would land in its own cache entry if that ever changed.
     */
    tag "${label}"
    container 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
    label 'high_cpu'
    storeDir "${DB_CACHE}/mmseqs_db_gpu"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(plain_db)

    output:
    path "${label}_mmdb_gpu"

    script:
    """
    set -euo pipefail
    mkdir -p ${label}_mmdb_gpu
    mmseqs makepaddedseqdb ${plain_db}/db ${label}_mmdb_gpu/db --threads ${task.cpus}
    """
}

process mmseqs2Search {
    tag "human_vs_${species} [${variant}${gpu ? ' gpu' : ''}]"
    container 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/${variant}", mode: 'copy', pattern: '*.tsv.gz'

    // mode_variant and out_name are computed in the workflow, not here. An `output:` val()
    // holding an expression is evaluated when the process is DECLARED, before any input is
    // bound, so a ternary on `gpu` in that position fails with "No such variable: gpu".
    // path() patterns interpolate per task and would be fine, but keeping both strings on
    // one side of the boundary means the CPU spelling is provably unchanged.
    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), val(variant), val(num_iter), val(gpu), val(mode_variant),
          val(out_name), path(target_db), path(query_db)

    // The mode rides in the `variant` slot, never in the `tool` slot: scoreDomainCalls
    // switches --dedup-fragments and the interval semantics on the tool name, so renaming
    // the tool would silently change how the arm is scored.
    output:
    tuple val(species), val(variant), val(mode_variant), path(out_name)

    script:
    def iter_flag = num_iter > 1 ? "--num-iterations ${num_iter}" : ""
    // -s is dropped in GPU mode rather than passed and ignored, so the command line in
    // .command.sh is a truthful record of what ran.
    def mode_flag = gpu ? "--gpu 1" : "-s ${params.mmseqs2_sensitivity}"
    """
    set -euo pipefail
    mkdir -p mmseqs_tmp
    mmseqs search \\
        ${query_db}/db ${target_db}/db result mmseqs_tmp \\
        --threads ${task.cpus} \\
        ${mode_flag} \\
        ${iter_flag} \\
        --max-seqs 1000 \\
        ${params.mmseqs2_extra_flags} \\
        -e ${params.evalue_report}

    # convertalis reads the SAME target database the search used. makepaddedseqdb renumbers
    # the database keys, so resolving a GPU result against the plain database would emit
    # the wrong accessions rather than fail.
    mmseqs convertalis \\
        ${query_db}/db ${target_db}/db result out.tsv \\
        --threads ${task.cpus} \\
        --format-output "query,target,qstart,qend,tstart,tend,bits,evalue"
    gzip -c out.tsv > ${out_name}
    """
}

process hhblitsSearch {
    /*
     * Profile-profile. Without params.hhblits_db this builds single-sequence profiles and
     * performs close to phmmer -- the run is still valid, it just is not measuring what
     * HHblits is famous for. README-sherlock.md has the UniRef30 download.
     */
    tag "human_vs_${species}"
    container 'quay.io/biocontainers/hhsuite@sha256:4bf9bb5229de18f522a94f4443c19fdcbb0f0cb0e6ea92f5390aa170bcb0a24f'
    label 'high_cpu'
    // A walltime kill usually arrives as SIGTERM, exit 143, and sometimes as no exit code
    // at all; retryOnKill covers both. Without this the default strategy is `terminate`, so
    // the four large targets running past the wall would take the whole run down with them
    // rather than being requeued with the longer limit the retry carries.
    errorStrategy { retryOnKill(task, 1) }
    maxRetries 1
    publishDir "${params.outdir}/regions/hhblits", mode: 'copy', pattern: '*.tsv.gz'

    input:
    tuple val(species), path(species_hhdb), path(human_hhdb)

    output:
    tuple val(species), val("hhblits"), val(params.hhblits_db ? "uniref30" : "single_seq"),
          path("human_vs_${species}.hhblits.tsv.gz")

    script:
    // -blasttab is HitList::PrintM8File in hhhitlist.cpp, one sprintf of 12 tab-separated
    // fields:
    //   1 query 2 target 3 matched/targetLen 4 targetLen 5 mismatch 6 gapopen
    //   7 qstart 8 qend 9 tstart 10 tend 11 evalue 12 score
    // Fields 3 and 4 are NOT BLAST's pident and alignment length, whatever the option's
    // "compatible to -outfmt 6" help text says: 3 is a fraction of the TARGET length and 4
    // is that length. Only 7-12 mean what the BLAST column of the same index means, and
    // those are the only ones read below.
    //
    // Reading by position is why the awk below has a known defect, left in deliberately.
    // A record whose TARGET name carries whitespace shifts every later field left, and the
    // row still comes out eight tab-separated columns wide and still looks like a hit.
    // Measured on ciona: exactly one row in the whole table, query MED23_HUMAN, target name
    // spread over five tokens beginning `1391093197`, so $7 held matched/targetLen (0.172)
    // instead of qstart (107). Those rows are dropped and counted by name in
    // evaluate_domain_calls.load_regions, which reports them per arm.
    //
    // Not fixed here because fixing it changes this script, which invalidates the storeDir
    // and re-runs nine 16-core searches to recover one row. The fix when this arm is
    // rebuilt for some other reason: fields 3-12 are always the LAST TEN whitespace tokens
    // however many the names take, so read them as $(NF-5) $(NF-4) $(NF-3) $(NF-2) $NF
    // $(NF-1), and take the target as the first $2..$(NF-10) token containing a `|`. The
    // per-arm drop count in the scoring log says whether it is ever worth doing.
    //
    // The database is addressed by a base name, not by a file: HHDatabase::buildDatabaseName
    // appends _a3m / _hhm / _cs219 plus the ffindex extensions, and hhsearch opens cs219
    // unconditionally (HHsearch::prepareDatabases passes initCs219 = true). Anything else
    // makes hhsearch exit 1 inside its constructor, before it searches. See the check below
    // for why that was invisible.
    def db_cache = params.db_cache ?: params.outdir
    """
    set -euo pipefail

    db=${species_hhdb}/db

    # ffindex_apply reports EXIT_SUCCESS whatever its children did -- it waits on each one
    # and uses the status only to fill a log column that the non-MPI build cannot even be
    # asked for (ffindex_apply_mpi.c, -l is behind HAVE_MPI). So a hhsearch that dies on
    # every entry leaves an empty results.ffdata and a green task. Check the inputs it
    # needs up front instead of trusting the exit code afterwards.
    for f in "\$db"_cs219.ffdata "\$db"_cs219.ffindex "\$db"_hhm.ffdata "\$db"_hhm.ffindex \\
             ${human_hhdb}/db_a3m.ffdata ${human_hhdb}/db_a3m.ffindex; do
        if [ ! -f "\$f" ]; then
            echo "hhblits database file missing: \$f" >&2
            echo "This is the pre-fix layout, where the ffindex files were named" >&2
            echo "a3m/hhm/cs219 rather than db_a3m/db_hhm/db_cs219. storeDir hands back" >&2
            echo "whatever is already cached, so rebuilding needs the old copy gone:" >&2
            echo "  rm -rf ${db_cache}/hhblits_db" >&2
            exit 1
        fi
    done

    ffindex_apply \\
        ${human_hhdb}/db_a3m.ffdata ${human_hhdb}/db_a3m.ffindex \\
        -d results.ffdata -i results.ffindex \\
        -- hhsearch -i stdin -d "\$db" -blasttab /dev/stdout -cpu ${task.cpus} -v 0

    ffindex_apply results.ffdata results.ffindex -- cat \\
    | awk 'NF >= 12 {print \$1 "\\t" \$2 "\\t" \$7 "\\t" \$8 "\\t" \$9 "\\t" \$10 "\\t" \$12 "\\t" \$11}' \\
    > hits.tsv

    # Same reason as above: no stage in the command pipeline below can report a failure,
    # so the row count is the only evidence that hhsearch ran at all. Every human profile
    # matching nothing in a whole proteome is not a distant-homology result, it is a broken
    # arm, and finding out here keeps the log that says why. A pair that genuinely finds
    # little still finds something; "exactly zero" is the shape of a failure.
    n=\$(wc -l < hits.tsv)
    echo "hhsearch rows for human_vs_${species}: \$n"
    if [ "\$n" -eq 0 ]; then
        echo "hhsearch emitted no hits at all for human_vs_${species}." >&2
        echo "ffindex_apply cannot report a child failure, so run one entry by hand:" >&2
        echo "  ffindex_get ${human_hhdb}/db_a3m.ffdata ${human_hhdb}/db_a3m.ffindex \\\\" >&2
        echo "    \\\$(head -1 ${human_hhdb}/db_a3m.ffindex | cut -f1) \\\\" >&2
        echo "    | hhsearch -i stdin -d \$db -blasttab /dev/stdout -cpu 1" >&2
        exit 1
    fi

    gzip -c hits.tsv > human_vs_${species}.hhblits.tsv.gz
    """
}

process foldseekDb {
    /*
     * One Foldseek structure database per proteome, cached. easy-search rebuilt the human
     * query database inside every task, so the 20_589 human mmCIF files were parsed and
     * 3Di-encoded 9 times instead of once. Cheaper per pass than ProstT5 -- this is file
     * parsing, not inference -- but it is 8 wasted passes over ~20k structures.
     */
    tag "${label}"
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    label 'high_cpu'
    storeDir "${DB_CACHE}/foldseek_db"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(structures)

    // Single directory output, label recovered from its name -- see prostt5Db.
    output:
    path "${label}_fsdb"

    script:
    """
    set -euo pipefail
    mkdir -p ${label}_fsdb
    foldseek createdb ${structures}/ ${label}_fsdb/db --threads ${task.cpus}
    """
}

process foldseekPaddedDb {
    /*
     * The GPU-layout copy of a target structure database. foldseek's own makepaddedseqdb
     * is not a thin wrapper around the mmseqs one: it pads the _ss (3Di) sub-database,
     * then renumbers the amino-acid, _ca and _h sub-databases to match, so all four stay
     * consistent. Verified against the pinned image -- one call on a foldseek createdb
     * output produces db_gpu, db_gpu_ss, db_gpu_ca and db_gpu_h.
     *
     * Also verified: a CPU search against the padded database returns results byte-identical
     * to the same search against the plain one, accessions included, so padding on its own
     * changes nothing about the answer. The GPU flag is what changes the prefilter.
     *
     * The copy at the end is load-bearing, not tidiness. Only the _ss sub-database is
     * actually rewritten; foldseek renames the amino-acid, _ca and _h keys with
     * `renamedbkeys --subdb-mode 1`, which writes ABSOLUTE SYMLINKS back into the plain
     * database instead of copying it. Under storeDir that leaves the padded directory
     * pointing at ${DB_CACHE}/foldseek_db, a path Nextflow never declares as an input to
     * foldseekSearch, so Apptainer would not bind it and the links would dangle inside the
     * container -- the same shape as the structures-directory symlink bug documented in
     * the workflow. `cp -RL` dereferences them so the directory stands on its own. The
     * price is one extra copy of each target proteome's coordinate data, which is the
     * bulk of a foldseek database; the mmseqs padded database needs none of this because
     * makepaddedseqdb writes it as real files throughout.
     */
    tag "${label}"
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    label 'high_cpu'
    storeDir "${DB_CACHE}/foldseek_db_gpu"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(plain_db)

    output:
    path "${label}_fsdb_gpu"

    script:
    """
    set -euo pipefail
    mkdir -p padded_tmp ${label}_fsdb_gpu
    foldseek makepaddedseqdb ${plain_db}/db padded_tmp/db --threads ${task.cpus}
    cp -RL padded_tmp/. ${label}_fsdb_gpu/
    """
}

process foldseekSearch {
    /*
     * Structure-structure search over two prebuilt databases. No createdb here.
     */
    tag "human_vs_${species}${gpu ? ' [gpu]' : ''}"
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/foldseek", mode: 'copy', pattern: '*.tsv.gz'

    // mode_variant and out_name come from the workflow -- see the note in mmseqs2Search on
    // why an output val() cannot hold a ternary over an input.
    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), val(gpu), val(mode_variant), val(out_name),
          path(target_db), path(query_db)

    // Tool stays "foldseek" so scoreDomainCalls keeps applying --dedup-fragments; the mode
    // rides in the variant slot. Unlike mmseqs the alphabet is unchanged between modes, so
    // the existing label keeps its meaning and only gains a suffix. The prefilter still
    // changes -- CPU runs `prefilter -s 9.5`, GPU runs `ungappedprefilter` -- which is the
    // reason the two arms are scored separately rather than treated as one result.
    output:
    tuple val(species), val("foldseek"), val(mode_variant), path(out_name)

    script:
    def gpu_flag = gpu ? "--gpu 1" : ""
    """
    set -euo pipefail
    mkdir -p foldseek_tmp
    foldseek search \\
        ${query_db}/db ${target_db}/db result foldseek_tmp \\
        --threads ${task.cpus} \\
        ${gpu_flag} \\
        -e ${params.evalue_report} \\
        --max-seqs 1000

    # Same database on both sides of search and convertalis -- makepaddedseqdb renumbers
    # keys, so a padded search resolved against the plain database yields wrong accessions.
    foldseek convertalis \\
        ${query_db}/db ${target_db}/db result out.tsv \\
        --threads ${task.cpus} \\
        --format-output "query,target,qstart,qend,tstart,tend,bits,evalue"

    # Foldseek names rows by structure filename (AF-<acc>-F<n>.cif). Reduce to the bare
    # accession so every arm keys the same way, and shift the interval by the fragment
    # offset first. AlphaFold models proteins over 2700 aa as overlapping 1400-residue
    # fragments on a 200-residue stride, each numbered from 1, so a hit on F<n> sits
    # (n-1)*200 before its true position. Verified on AF-A0A087WUL8-F2: auth_seq_id
    # 1..1400, SIFTS xref UniProt 201..1600.
    awk -F'\t' 'BEGIN{OFS="\t"} {
        for (i = 1; i <= 2; i++) {
            # One match() only. An earlier version called a helper that ran its own
            # match(), which reset RSTART before this substr() used it and emptied the
            # accession column outright.
            if (match(\$i, /AF-[A-Z0-9]+-F[0-9]+/)) {
                tok = substr(\$i, RSTART, RLENGTH)     # AF-<acc>-F<n>
                split(tok, p, "-")                     # p[2]=accession, p[3]=F<n>
                off = (substr(p[3], 2) + 0 - 1) * 200
                if (off) { \$(2 * i + 1) += off; \$(2 * i + 2) += off }
                \$i = p[2]
            }
        }
        print
    }' out.tsv | gzip -c > ${out_name}
    """
}

process reseekConvert {
    /*
     * Build a Reseek .bcb database from a directory of structures. Structure-based, so it
     * sits under the same staged-structures guard as Foldseek and Folddisco.
     */
    tag "${species}"
    container 'quay.io/biocontainers/reseek@sha256:24f7c37150dd2c2f2f322b1387a08d2d1a4a279f46f98f1051f1745417675752'
    label 'high_cpu'
    storeDir "${DB_CACHE}/reseek_db"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(structures)

    output:
    tuple val(species), path("${species}.bca"), path("${species}.mu.fasta")

    script:
    """
    set -euo pipefail
    # -bca, not -bcb: .bca is the binary C-alpha format Reseek recommends for databases.
    # -threads, not -t. Both taken from `reseek` with no arguments in the pinned image,
    # after -bcb failed with "Unknown option bcb" -- the flags used before came from a
    # README summary rather than from the binary.
    # STRUCTS accepts a directory and .cif/.mmcif, both confirmed in that same usage text.
    # A .files list, not the directory. Nextflow stages `path(structures)` as a SYMLINK,
    # and reseek's directory walk does not descend into one: `reseek -convert mouse` on a
    # staged 21_452-structure proteome reported "0 chains" and then SEGFAULTED on the empty
    # input. foldseekDb survives the same staging only because it writes `${structures}/`
    # with a trailing slash, which forces the symlink to resolve.
    #
    # `NAME.files` is a documented STRUCTS form -- "Text file with one STRUCT per line" --
    # so this sidesteps directory walking entirely. find -L follows the staged symlink and
    # the per-file ones underneath it, which was verified inside this exact container.
    find -L ${structures}/ \\( -name '*.cif' -o -name '*.mmcif' -o -name '*.pdb' \\) \\
        | sort > ${species}.files

    # Reseek segfaults on zero structures rather than reporting an error, so an empty list
    # has to be caught here or the failure arrives as exit 139 with nothing to read.
    n_structs=\$(wc -l < ${species}.files)
    echo "reseek ${species}: \${n_structs} structures listed" >&2
    if [ "\$n_structs" -eq 0 ]; then
        echo "no .cif/.mmcif/.pdb found under ${structures}/ -- reseek would segfault on this" >&2
        exit 1
    fi

    reseek -convert ${species}.files -bca ${species}.bca \\
        -threads ${task.cpus} -log ${species}.convert.log

    # Mu is Reseek's 36-letter structural alphabet: -convert2mu encodes each structure's
    # local backbone geometry as a sequence, and -search uses that as a PREFILTER, matching
    # Mu strings to shortlist candidates before doing 3D alignment on the survivors. The
    # binary's own usage says "Accelerates search with -db_mu option".
    #
    # Without it every query is structurally aligned against every target. That is what a
    # 964-query midi search against zebrafish was doing when it reached 1.37 GB of hits in
    # 100 minutes and had not finished after 26 hours.
    #
    # Built here rather than at search time because it depends only on the target proteome,
    # so it caches under storeDir beside the .bca and is paid for once per species.
    #
    # From the .bca when that works, since re-reading every structure is the expensive half
    # of conversion; .bca is listed as a valid STRUCTS form in the same usage text. Falling
    # back to the .files list rather than trusting that: this process already carries a scar
    # from flags taken off a README instead of out of the binary.
    if ! reseek -convert2mu ${species}.bca -fasta ${species}.mu.fasta \\
            -threads ${task.cpus} -log ${species}.mu.log 2> mu.err; then
        cat mu.err >&2
        echo "convert2mu from .bca failed; retrying from the .files list" >&2
        rm -f ${species}.mu.fasta
        reseek -convert2mu ${species}.files -fasta ${species}.mu.fasta \\
            -threads ${task.cpus} -log ${species}.mu.log
    fi
    """
}

process reseekSearch {
    tag "human_vs_${species}"
    container 'quay.io/biocontainers/reseek@sha256:24f7c37150dd2c2f2f322b1387a08d2d1a4a279f46f98f1051f1745417675752'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/reseek", mode: 'copy', pattern: '*.tsv.gz'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(db), path(db_mu), path(human_bca)

    // Variant is the mode actually run, not a hardcoded string. This said "sensitive"
    // while params.reseek_mode was "verysensitive", so every reseek row in every metrics
    // table named a setting the search had not used -- and switching modes would not have
    // changed the label, so the two arms would have silently collided in the results.
    output:
    tuple val(species), val("reseek"), val(params.reseek_mode),
          path("human_vs_${species}.reseek.tsv.gz")

    script:
    // Bound as locals rather than interpolated inline. `${db}` followed by more flags
    // tripped the Groovy lexer at that column; naming them keeps the script block
    // plain text.
    // Query is now a cached .bca like the target, not a structure directory: reseek's
    // own help lists .bca as the recommended DB format and -search takes the same
    // STRUCTS argument for either side, so human is converted once instead of per task.
    def q_dir   = human_bca.toString()
    def db_file = db.toString()
    def mu_file = db_mu.toString()
    // aq, not pctid, in the score slot: it is Reseek's own homology measure (alignment
    // quality 0-1, >0.5 suggests homology) and leads its default output. pctid is percent
    // identity, which ranks similar sequences rather than probable homologs.
    // Reseek DOES report an E-value -- an earlier note here claimed it did not.
    def cols    = "query+target+qlo+qhi+tlo+thi+aq+evalue"
    def mode    = params.reseek_mode
    """
    set -euo pipefail
    # One of -fast/-sensitive/-verysensitive is REQUIRED. Default is -verysensitive: the
    # claim under test is remote-homolog detection, and benchmarking an incumbent below its
    # strongest documented setting is the tell reviewers look for.
    # -dbmu is the prefilter. Spelled as the binary's own usage synopsis spells it,
    # "reseek -search STRUCTS -db STRUCTS [-dbmu db_mu.fasta]", not as the prose two lines
    # below it spells it ("-db_mu option"); the synopsis is what the binary prints for its
    # own arguments. If this ever fails with "Unknown option dbmu", the prose was right.
    #
    # -evalue is pinned rather than inherited. The usage says "Max E-value (default 10
    # unless -verysensitive)", so -verysensitive silently relaxes the cutoff, and that
    # governs output volume as much as it governs sensitivity: one midi species reached
    # 1.37 GB of hits in 100 minutes under the relaxed default. Every other arm in this
    # benchmark reports at params.evalue_report, so reseek reporting at something else
    # would have been comparing arms at different thresholds -- and the reseek arm's output
    # is read back by scoreDomainCalls through polars, which does not stream compressed
    # CSV, so an unbounded arm costs scoring memory too.
    reseek -search ${q_dir} -db ${db_file} -dbmu ${mu_file} -${mode} \\
        -evalue ${params.evalue_report} -columns ${cols} \\
        -threads ${task.cpus} -log search.log -output raw.tsv

    # Accession normalisation lives in bin/normalize_reseek.awk -- see the note there.
    awk -f ${projectDir}/bin/normalize_reseek.awk raw.tsv \\
      | gzip -c > human_vs_${species}.reseek.tsv.gz
    """
}

process prostt5Weights {
    /*
     * ProstT5 model weights, fetched once. Needs outbound internet, same constraint as the
     * structure download, so it is checked rather than left to stall.
     */
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    label 'high_cpu'
    // The model weights depend on nothing this pipeline varies -- not the query set, not
    // the targets -- so they belong in the shared cache rather than being re-downloaded
    // into each run's own outdir.
    // Leaf name kept as `prostt5`, not `prostt5_weights`: this used to store under
    // ${params.outdir}/prostt5, and DB_CACHE defaults to params.outdir, so keeping the leaf
    // means an existing weights download is still found instead of being orphaned and
    // re-fetched. Sharing comes from DB_CACHE, not from renaming the directory.
    storeDir "${DB_CACHE}/prostt5"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    output:
    path "weights"

    script:
    """
    set -euo pipefail
    # No --fail: the root of this host answers HTTP 404 (checked 2026-09-24), so --fail
    # would call an online machine offline. Any HTTP answer at all means the host is
    # reachable; curl exits nonzero only when it cannot connect or times out.
    if ! curl --silent --head --max-time 30 https://foldseek.steineggerlab.workers.dev >/dev/null 2>&1; then
        echo "no outbound internet from this node -- cannot fetch ProstT5 weights." >&2
        echo "Download them elsewhere and pass --prostt5_weights <dir>." >&2
        exit 1
    fi
    mkdir -p tmp
    foldseek databases ProstT5 weights tmp
    """
}

process prostt5Db {
    /*
     * ProstT5 3Di prediction for ONE proteome, cached. This exists because easy-search
     * rebuilds its query database inside every task: with human as the query against 9
     * targets, the whole human proteome was re-encoded 9 times -- 90_236_496 of the arm's
     * 173_017_199 residues, 52% of its compute, spent recomputing an identical answer.
     * ProstT5 is a neural net, so that waste is inference time, not file parsing.
     *
     * hhblitsBuildDB already had this shape: one channel carrying human plus every
     * species, each built once. This is the same pattern applied to the expensive arm.
     */
    tag "${label}"
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    cpus   { Math.max(1, (params.prostt5_cpus as int).intdiv(task.attempt)) }
    memory { MemoryUnit.of(params.prostt5_memory) * task.attempt }
    time   { params.prostt5_time }
    errorStrategy { retryOnKill(task, 3) }
    maxRetries 3
    storeDir "${DB_CACHE}/prostt5_db"

    input:
    tuple val(label), path(fasta), path(weights)

    // ONE directory output, and the skipped list lives INSIDE it. A directory under
    // storeDir alongside a second output is the shape that produced recurring "Directory
    // not empty" failures elsewhere in this repo; nesting keeps it to a single output.
    // The label is recovered in the workflow from the directory name.
    output:
    path "${label}_prostt5"

    script:
    """
    set -euo pipefail
    mkdir -p ${label}_prostt5 tmp

    # Length filter -- see params.prostt5_max_len. Applied here rather than at search time
    # so query and target proteomes are filtered by one rule in one place.
    printf 'accession\\tlength\\n' > ${label}_prostt5/skipped.tsv
    awk -v maxlen=${params.prostt5_max_len} -v skipped=${label}_prostt5/skipped.tsv '
        function flush(   parts, acc) {
            if (hdr == "") return
            if (length(seq) <= maxlen) { print hdr; print seq; return }
            split(substr(hdr, 2), parts, "|")
            acc = (parts[2] != "") ? parts[2] : parts[1]
            print acc "\t" length(seq) >> skipped
        }
        /^>/ { flush(); hdr = \$0; seq = ""; next }
        { seq = seq \$0 }
        END { flush() }
    ' ${fasta} > filtered.fasta

    n_skipped=\$(( \$(wc -l < ${label}_prostt5/skipped.tsv) - 1 ))
    echo "prostt5 ${label}: dropped \${n_skipped} sequences longer than ${params.prostt5_max_len} aa" >&2

    # createdb is where ProstT5 runs. See the note in prostt5Search on why a nonzero exit
    # has to be inspected rather than trusted.
    set +e
    foldseek createdb filtered.fasta ${label}_prostt5/db \\
        --prostt5-model ${weights} \\
        ${params.prostt5_gpu ? '--gpu 1' : ''} \\
        --threads ${task.cpus} \\
        2> createdb.err
    rc=\$?
    set -e
    cat createdb.err >&2
    if [ "\$rc" -ne 0 ]; then
        if grep -qEi 'killed|cannot allocate|bad_alloc|out of memory' createdb.err; then
            echo "prostt5 ${label}: createdb was OOM-killed; re-raising as 137 to trigger retry" >&2
            exit 137
        fi
        exit "\$rc"
    fi
    """
}

process prostt5Search {
    /*
     * Foldseek over 3Di predicted from SEQUENCE on both sides -- no structures anywhere.
     * That is what makes this the differentiating baseline: it runs on every species,
     * including those where AlphaFold coverage is too thin for Foldseek or Reseek.
     *
     * Both databases arrive prebuilt from prostt5Db, so no ProstT5 inference happens here.
     */
    tag "human_vs_${species}"
    container 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/prostt5", mode: 'copy', pattern: '*.tsv.gz'
    publishDir "${params.outdir}/regions/prostt5", mode: 'copy', pattern: '*_skipped.tsv'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(target_db), path(query_db)

    output:
    tuple val(species), val("prostt5"), val("3di_from_seq"),
          path("human_vs_${species}.prostt5.tsv.gz"),      emit: regions
    path "human_vs_${species}.prostt5_skipped.tsv",        emit: skipped

    script:
    """
    set -euo pipefail
    mkdir -p tmp

    # The coverage gap is published from here rather than from prostt5Db, so one file per
    # comparison names both sides. These instances still count against ProstT5 in the
    # eval's tool-independent reachable denominator -- that is the honest accounting, and
    # this file is what keeps it from reading as unexplained missing recall.
    printf 'accession\\tside\\tlength\\n' > human_vs_${species}.prostt5_skipped.tsv
    awk -v side=query  'NR>1 {print \$1"\t"side"\t"\$2}' ${query_db}/skipped.tsv \\
        >> human_vs_${species}.prostt5_skipped.tsv
    awk -v side=target 'NR>1 {print \$1"\t"side"\t"\$2}' ${target_db}/skipped.tsv \\
        >> human_vs_${species}.prostt5_skipped.tsv

    # A database built this way carries predicted 3Di only, with no Ca coordinates, so
    # TMalign-based alignment types and TM-score/LDDT outputs are unavailable here. The
    # columns below are all sequence-space and unaffected.
    foldseek search \\
        ${query_db}/db ${target_db}/db result tmp \\
        --threads ${task.cpus} \\
        -e ${params.evalue_report} \\
        --max-seqs 1000

    foldseek convertalis \\
        ${query_db}/db ${target_db}/db result out.tsv \\
        --threads ${task.cpus} \\
        --format-output "query,target,qstart,qend,tstart,tend,bits,evalue"

    awk -F'\t' 'BEGIN{OFS="\t"} {
        for (i = 1; i <= 2; i++) {
            n = split(\$i, p, "|"); if (n >= 2) \$i = p[2]
        }
        print
    }' out.tsv | gzip -c > human_vs_${species}.prostt5.tsv.gz
    """
}

process folddiscoIndex {
    /*
     * Folddisco indexes discontinuous geometric motifs rather than sequences or 3Di
     * strings, so it needs its own index per target proteome. storeDir keeps it: unlike
     * the kmerseek indices this one is reused by every query chunk, so rebuilding it per
     * task would be pure waste.
     */
    tag "${species}"
    container params.folddisco_image
    label 'high_cpu'
    storeDir "${DB_CACHE}/folddisco_index"

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(structures)

    output:
    tuple val(species), path("${species}_folddisco")

    script:
    """
    set -euo pipefail
    # folddisco decides its input mode by is_dir() on the path it is given
    # (src/cli/workflows/build_index.rs:110). A path that is NOT a directory -- missing, or
    # a symlink that dangles inside the container -- falls through to the Foldcomp branch
    # and panics with "Failed to read Foldcomp DB lookup", which names the wrong cause.
    # These checks report the real state first.
    #
    # Note what this canNOT diagnose: if .command.out is EMPTY, none of this ran, and the
    # problem is upstream of the script entirely -- the container's ENTRYPOINT stopping
    # Nextflow from invoking bash. That is what the original failures were, and the absence
    # of these messages was the evidence, misread at the time as the guard not firing.
    echo "=== staged input as seen inside the container ==="
    ls -ld ${structures} || echo "  ${structures} does not exist"
    if [ -L ${structures} ]; then
        echo "  symlink -> \$(readlink ${structures})"
        [ -e ${structures} ] || echo "  !! DANGLING: target not reachable inside the container"
    fi
    if [ ! -d ${structures} ]; then
        echo "" >&2
        echo "${structures} is not a directory inside the container." >&2
        echo "folddisco will read this as a Foldcomp database and panic with" >&2
        echo "'Failed to read Foldcomp DB lookup', which names the wrong cause." >&2
        echo "Check that ${params.structures}/${species} exists and holds AF-*.cif files:" >&2
        echo "  ls -l ${params.structures}/${species} | head" >&2
        exit 1
    fi

    n=\$(find -L ${structures}/ -name 'AF-*.cif*' 2>/dev/null | wc -l)
    echo "  structures visible: \$n"
    if [ "\$n" -eq 0 ]; then
        echo "${structures} is a directory but holds no AF-*.cif files." >&2
        echo "Run 'make fetch-structures'." >&2
        exit 1
    fi

    # An ABSOLUTE path, deliberately, not the staged ${structures} symlink. The index
    # records where it read each structure from and REOPENS those files at query time --
    # `folddisco query` reads the matched target CIFs, it does not answer from the index
    # alone. Given a staged relative path it records "${species}/AF-x.cif", which resolves
    # to nothing in the query task's work directory, and every query then panics with
    # "Failed to read CIF file". That was invisible for the whole life of this pipeline:
    # folddiscoQuery discarded folddisco's stderr, so a chunk where all 1030 structures
    # crashed looked exactly like one that legitimately matched nothing, and folddisco
    # scored a flat zero that read as a result.
    #
    # The absolute path is RESOLVED FROM THE STAGED SYMLINK, not rebuilt from
    # params.structures. params.structures is routinely given relative to the launch
    # directory (the midi run passes --structures ../data/midi/structures), so a path
    # built from it resolves to nothing inside the container; and the directory it names
    # can itself be a symlink to somewhere else (midi/structures -> data/structures), so
    # the reconstructed string is wrong twice over. The staged symlink is what Nextflow
    # bound into the container, so whatever it resolves to is reachable at that absolute
    # path here -- the find -L count above is the proof. That target is the directory
    # fetchStructures wrote, which outlives every work directory, so the paths recorded in
    # the index stay valid whenever the stored index is reused. The staged input is also
    # what makes Nextflow bind the directory in at all -- the checks read the symlink,
    # folddisco reads the real path.
    # `|| true` so a readlink that fails does not trip `set -e` before the guard below
    # can say what went wrong.
    STRUCT_ABS=\$(readlink -f ${structures} || true)
    if [ -z "\$STRUCT_ABS" ]; then
        echo "Could not resolve ${structures} to an absolute path." >&2
        echo "The index would record paths that no query task can reopen." >&2
        exit 1
    fi
    echo "  structures absolute path: \$STRUCT_ABS"
    if [ ! -d "\$STRUCT_ABS" ] || [ ! -r "\$STRUCT_ABS" ]; then
        echo "\$STRUCT_ABS is not a readable directory inside the container." >&2
        echo "The index would record paths that no query task can reopen." >&2
        exit 1
    fi

    mkdir -p ${species}_folddisco
    # -v so a failure says something. Without it folddisco exits 1 silently and the only
    # thing in the log is Nextflow's unrelated "Command 'ps' ... cannot be found" warning.
    folddisco index -v \\
        -p "\$STRUCT_ABS" \\
        -i ${species}_folddisco/index \\
        -t ${task.cpus}
    """
}

process folddiscoQuery {
    /*
     * One chunk of human query structures against one species index.
     *
     * A failed or empty single query must not take the chunk down with it: Folddisco
     * returns nothing for structures with no matched motif, which is a real result, and
     * AlphaFold coverage is incomplete so some queries have no structure at all.
     */
    tag "human_vs_${species} chunk ${chunk}"
    container params.folddisco_image
    label 'high_cpu'

    // target_structures is never named in the script. It is staged so that Nextflow binds
    // ${params.structures}/${species} into the container, which is where the index recorded
    // its structures and where `folddisco query` reopens them from. Drop this input and
    // every query panics on "Failed to read CIF file" again.
    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(index), path(target_structures), path(human_structures),
          val(chunk)

    output:
    tuple val(species), path("human_vs_${species}.folddisco.chunk${chunk}.hits.tsv")

    script:
    """
    set -euo pipefail
    find -L ${human_structures}/ -name 'AF-*.cif' | sort \\
      | awk 'NR % ${params.folddisco_chunks} == ${chunk}' > chunk.list

    # The query-side interval has to be reconstructed from the query string, because
    # folddisco has no other channel for it. Its per-match row carries the TARGET residues
    # it placed plus a `query_residues` column that is just the -q string echoed back
    # verbatim (build_match_result_columns closes over it; every row is identical). Match i
    # of the target list corresponds to residue i of the query list, so the two zip.
    #
    # Omitting -q searches the whole structure, which is what this arm wants, but it also
    # makes query_residues the EMPTY STRING -- query_pdb.rs keeps the original argument
    # when no residues were parsed rather than expanding it to the residues it used. The
    # column is then blank on every row and folddisco_to_regions.py has no query side to
    # report, so it dropped every hit and each chunk came out zero bytes. Naming the
    # residues explicitly asks for the same search and gets them echoed back.
    cat > residues.awk <<'AWK'
\$1 == "loop_" { inloop = 1; nf = 0; delete idx; next }
inloop && substr(\$1, 1, 11) == "_atom_site." { idx[substr(\$1, 12)] = ++nf; next }
inloop && substr(\$1, 1, 1) == "_" { inloop = 0; next }
inloop && nf > 0 && \$1 == "ATOM" {
    if (!("label_atom_id" in idx)) next
    if (\$(idx["label_atom_id"]) != "CA") next
    ch = ("auth_asym_id" in idx) ? \$(idx["auth_asym_id"]) : \$(idx["label_asym_id"])
    rn = ("auth_seq_id" in idx) ? \$(idx["auth_seq_id"]) : \$(idx["label_seq_id"])
    # parse_query_string wants a single-letter chain and a plain integer, and panics on
    # anything else. Skip rather than hand it something it will die on.
    if (ch !~ /^[A-Za-z]\$/) next
    if (rn !~ /^[0-9]+\$/) next
    printf "%s%s%s", sep, ch, rn; sep = ","
}
END { if (sep != "") print "" }
AWK

    : > chunk_hits.tsv
    : > folddisco.err
    n_queried=0
    n_no_residues=0
    n_failed=0
    n_no_hits=0
    while read -r f; do
        acc=\$(basename "\$f" | cut -d- -f2)
        q=\$(awk -f residues.awk "\$f")
        if [ -z "\$q" ]; then
            n_no_residues=\$((n_no_residues + 1))
            echo "no CA residues parsed from \$f" >&2
            continue
        fi
        n_queried=\$((n_queried + 1))

        # A single bad structure still must not take the chunk down -- AlphaFold coverage is
        # incomplete and some models have no matchable motif. But the stderr is no longer
        # discarded: with 2>/dev/null a folddisco that failed on all 1030 structures in a
        # chunk looked exactly like one that legitimately matched nothing, so there was
        # nothing left to read that could tell the two apart.
        if folddisco query \\
            -i ${index}/index \\
            -p "\$f" \\
            -q "\$q" \\
            -t ${task.cpus} \\
            --top ${params.folddisco_top} \\
            > hits.tsv 2>> folddisco.err; then
            :
        else
            n_failed=\$((n_failed + 1))
            echo "folddisco query exited nonzero on \$f" >> folddisco.err
            continue
        fi

        if [ ! -s hits.tsv ]; then
            n_no_hits=\$((n_no_hits + 1))
            continue
        fi
        # Accumulate, do NOT convert. This is the folddisco image and it has no python,
        # so calling folddisco_to_regions.py here exits 127 and set -e takes the chunk
        # down. That was invisible until the index paths were fixed: every query failed
        # and `continue`d before ever reaching the converter, so the missing interpreter
        # only surfaced once folddisco started returning hits.
        #
        # The accession is prefixed as column 1 because folddisco does not echo the query
        # name, and once rows from many queries share a file nothing else says which query
        # a row came from. Comments and blanks are dropped here rather than downstream, so
        # the prefix cannot turn a '#' line into data.
        awk -v acc="\$acc" 'NF && \$0 !~ /^#/ { print acc "\t" \$0 }' hits.tsv \\
            >> chunk_hits.tsv
    done < chunk.list

    echo "chunk ${chunk}: queried \$n_queried, no residues \$n_no_residues, failed \$n_failed, no hits \$n_no_hits"
    echo "folddisco hit rows accumulated: \$(wc -l < chunk_hits.tsv)"
    if [ -s folddisco.err ]; then
        echo "--- folddisco stderr (first 40 lines) ---" >&2
        head -40 folddisco.err >&2
    fi

    # Per chunk, zero rows is still a legitimate answer: a chunk can be a handful of
    # structures in a mini run, and a distant pair can genuinely match nothing. The
    # "nothing anywhere" check belongs one level up, in folddiscoMerge, where the whole
    # species is in view. What is NOT legitimate here is every query failing.
    if [ "\$n_queried" -gt 0 ] && [ "\$n_failed" -eq "\$n_queried" ]; then
        echo "folddisco query failed on all \$n_queried structures in chunk ${chunk}." >&2
        exit 1
    fi

    mv chunk_hits.tsv human_vs_${species}.folddisco.chunk${chunk}.hits.tsv
    """
}

process folddiscoMerge {
    tag "${species}"
    label 'python'
    publishDir "${params.outdir}/regions/folddisco", mode: 'copy', pattern: '*.tsv.gz'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(species), path(chunks)

    output:
    tuple val(species), val("folddisco"), val("motif"),
          path("human_vs_${species}.folddisco.tsv.gz")

    script:
    """
    set -euo pipefail
    # The conversion runs HERE, not in folddiscoQuery: this process carries
    # `label 'python'` and so has an interpreter, and the folddisco image does not. One
    # call over the whole species also replaces what would otherwise be one python startup
    # per query structure, which is up to ~1030 per chunk.
    cat ${chunks} > all_hits.tsv
    : > regions.tsv
    if [ -s all_hits.tsv ]; then
        folddisco_to_regions.py \\
            --hits all_hits.tsv \\
            --accession-column \\
            --out regions.tsv
    fi

    # This is the first point where a whole proteome is in view, so it is where "returned
    # nothing for anything" can be told apart from "returned nothing for this pair". A
    # single query matching no motif is ordinary; every human structure matching nothing in
    # an entire proteome is not a distant-homology result, it is a broken arm. The previous
    # version gzipped 20 empty chunks into a valid 20-byte file and exited 0, and the
    # emptiness only showed up weeks later as a bar of length zero in the report, by which
    # time the task logs that would have explained it were gone.
    n=\$(wc -l < regions.tsv)
    echo "folddisco rows for human_vs_${species}: \$n"
    if [ "\$n" -eq 0 ]; then
        echo "folddisco produced no regions at all for human_vs_${species}." >&2
        echo "Check a folddiscoQuery task's .command.err for this species: it keeps" >&2
        echo "folddisco's stderr, per-chunk counts of failed and empty queries, and how" >&2
        echo "many hit rows it accumulated. Zero accumulated rows is a search problem;" >&2
        echo "rows accumulated but none converted is a parse problem, and" >&2
        echo "folddisco_to_regions.py fails loudly with the reason in that case." >&2
        exit 1
    fi

    gzip -c regions.tsv > human_vs_${species}.folddisco.tsv.gz
    """
}

process hmmscanAnnotate {
    /*
     * The reference ceiling, not a competitor: human proteins straight against Pfam-A.
     * No target proteome and no domain transfer, so its coordinates are already
     * query-side domain calls. Everything else is trying to reach this without the
     * Pfam library in hand.
     */
    tag "hmmscan_human"
    container 'quay.io/biocontainers/hmmer@sha256:7a2b317b8d2fd3650b4924a8482cddeb940d4a0746c6a1501ff03ac1b7439e0c'
    label 'high_cpu'
    publishDir "${params.outdir}/regions/hmmscan", mode: 'copy', pattern: '*.tsv.gz'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple path(human_fasta), path(pfam_hmm), path(pfam_hmm_aux)

    output:
    tuple val("hmmscan"), path("human.hmmscan.tsv.gz")

    script:
    // \$4 query protein, \$2 Pfam accession, \$20/\$21 env coords on the query,
    // \$14 domain bitscore, \$13 i-Evalue.
    """
    set -euo pipefail
    # -o /dev/null is load-bearing, not tidiness. --domtblout /dev/stdout puts the table
    # on stdout, and without -o hmmscan's human-readable report goes to the SAME stream.
    # --noali drops the alignment blocks but not the per-sequence and per-domain tables,
    # whose rows reach 22 fields and so pass the NF filter below. Their columns then get
    # read as domtbl columns: an E-value like 8.4e+03 landing in \$20 is what crashed the
    # ceiling arm on its first real run. The crash was the lucky case -- a report row whose
    # \$20 and \$21 happen to look like coordinates enters the ceiling as a fabricated domain
    # call, and this arm is the reference every other tool is scored against.
    hmmscan \\
        --domtblout /dev/stdout \\
        -o /dev/null \\
        --noali \\
        -E ${params.evalue_report} --domE ${params.evalue_report} \\
        --cpu ${task.cpus} \\
        ${pfam_hmm} ${human_fasta} \\
    | grep -v '^#' \\
    | awk 'NF >= 22 {print \$4 "\\t" \$2 "\\t" \$20 "\\t" \$21 "\\t" \$14 "\\t" \$13}' \\
    | gzip -c > human.hmmscan.tsv.gz
    """
}

// ---------------------------------------------------------------------------
// HHblits profile databases
// ---------------------------------------------------------------------------

process hhblitsBuildDB {
    tag "${label}"
    container 'quay.io/biocontainers/hhsuite@sha256:4bf9bb5229de18f522a94f4443c19fdcbb0f0cb0e6ea92f5390aa170bcb0a24f'
    label 'high_cpu'
    // The nine target databases are identical between the midi and full runs and cost
    // ~36 min each to build, so they belong in the shared cache alongside every other
    // per-target database. The human entry is keyed by query-set digest (HUMAN_LABEL),
    // which is what makes sharing this directory safe -- see the note in the workflow.
    storeDir "${DB_CACHE}/hhblits_db"

    // This process is the one that proved the point, on 2026-09-05: a storeDir database
    // build with no error strategy of its own is a single point of failure for the entire
    // run. zmays came back with an empty exit status -- "terminated by the external
    // system" -- and took 582 running tasks down with it. See retryOnKill above.
    //
    // Retrying costs a full rebuild, because a killed task leaves nothing in the store.
    // That is ~45 min for the largest proteome here against the ~14 h of queue and compute
    // that the alternative threw away.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(label), path(fasta), val(is_query)

    // Bare path, not a tuple: storeDir supports only val/path outputs and silently does
    // nothing for a tuple. The label comes back off the directory name via label_dbs,
    // the same way every other cached database in this pipeline recovers it.
    output:
    path "${label}_hhdb"

    script:
    def n_iter = params.hhblits_db ? "2" : "0"
    """
    set -euo pipefail
    mkdir -p ${label}_hhdb

    # hhsuite addresses a database by a BASE NAME and derives every file from it by
    # appending _a3m / _hhm / _cs219 plus the ffindex extensions
    # (HHDatabase::buildDatabaseName). The base here is <label>_hhdb/db, so each file has
    # to carry the db_ prefix. They used to be named a3m.ffdata / hhm.ffdata / cs219.ffdata,
    # which is a directory hhsearch cannot address by any base at all: it went looking for
    # hhm_cs219.ffdata and exited 1 before searching anything.
    #
    # seq.ff* stays plain because it is this script's own scratch and is never handed to
    # hhsuite as a database.
    ffindex_from_fasta -s ${label}_hhdb/seq.ffdata ${label}_hhdb/seq.ffindex ${fasta}

    if [ -n "${params.hhblits_db ?: ''}" ]; then
        ffindex_apply ${label}_hhdb/seq.ffdata ${label}_hhdb/seq.ffindex \\
            -d ${label}_hhdb/db_a3m.ffdata -i ${label}_hhdb/db_a3m.ffindex \\
            -- hhblits -i stdin -d ${params.hhblits_db} -oa3m stdout -n ${n_iter} -cpu 1 -v 0
    else
        ffindex_apply ${label}_hhdb/seq.ffdata ${label}_hhdb/seq.ffindex \\
            -d ${label}_hhdb/db_a3m.ffdata -i ${label}_hhdb/db_a3m.ffindex \\
            -- awk '/^>/{print} !/^>/{print toupper(\$0)}'
    fi

    # Target databases also need hhm + cs219; the query database only needs a3m. Driven by
    # the is_query flag, not by matching the label against "human" -- the human label now
    # carries a query-set digest, so a string test against it silently stopped firing.
    if [ "${is_query}" != "true" ]; then
        ffindex_apply ${label}_hhdb/db_a3m.ffdata ${label}_hhdb/db_a3m.ffindex \\
            -d ${label}_hhdb/db_hhm.ffdata -i ${label}_hhdb/db_hhm.ffindex \\
            -- hhmake -i stdin -o stdout -v 0
        cstranslate -f -x 0.3 -c 4 -I a3m -i ${label}_hhdb/db_a3m -o ${label}_hhdb/db_cs219
        sort -k3 -n ${label}_hhdb/db_cs219.ffindex | cut -f1 > ${label}_hhdb/db.sort
    fi

    # storeDir caches whatever this task leaves behind, so a database built from failed
    # ffindex_apply children would be handed to every future run without ever being
    # rebuilt. ffindex_apply exits 0 regardless of its children (see hhblitsSearch), so
    # the file sizes are the only check available. Fail here rather than cache a shell.
    expected="${label}_hhdb/db_a3m.ffdata ${label}_hhdb/db_a3m.ffindex"
    if [ "${is_query}" != "true" ]; then
        expected="\$expected ${label}_hhdb/db_hhm.ffdata ${label}_hhdb/db_hhm.ffindex"
        expected="\$expected ${label}_hhdb/db_cs219.ffdata ${label}_hhdb/db_cs219.ffindex"
    fi
    for f in \$expected; do
        if [ ! -s "\$f" ]; then
            echo "\$f is missing or empty after building ${label}_hhdb." >&2
            echo "ffindex_apply reports success even when every child failed, so an empty" >&2
            echo "file here means hhblits/hhmake/cstranslate died on every entry." >&2
            exit 1
        fi
    done
    """
}

// ===========================================================================
// EVALUATION — transfer target domains onto query regions, score against truth
// ===========================================================================

process scoreDomainCalls {
    /*
     * One task per (species, scoring group), scored against EVERY truth set. Reads each
     * arm's regions, transfers Pfam labels through the target interval, scores the
     * resulting query-side calls against each human_*_truth.parquet in turn. Emits
     * per-call detail (for downstream re-cutting) and a metrics row per (arm, truth set).
     *
     * The truth sets live inside one task rather than one task each because the region
     * file is the only large input scoring reads, and a task that is repeated per truth
     * set faults the same file in again from the shared filesystem every time. See the
     * measurement in the workflow, above `truth_bundle`.
     */
    // The tag names the group -- a tool, or `kmerseek:<alphabet>` -- and how many arms it
    // holds, which is what tells the two dozen tasks of one species apart in the log.
    tag "${species} / ${group} (${tools.size()} arms x ${truth_labels.size()} truth)"
    // Its own label, NOT 'python'. Config directives beat script-declared ones, so while
    // this carried the python label that label's flat memory silently overrode the sizing
    // below. The scoring label sets the container and nothing else.
    label 'python_scoring'
    // Memory from the LARGEST arm, time from the SUM. The python loop is sequential, so
    // peak RSS is set by the biggest single regions file while wall clock is additive.
    // Sizing memory on the sum would reserve ~376x what any moment needs.
    memory { scoreMemory(regions instanceof List ? regions.max { it.size() } : regions,
                         task.attempt) }
    // Walltime scales with the truth sets now that they share a task: the arms are scored
    // sequentially per truth set, so wall clock is additive over them the same way it is
    // over arms and dedup modes.
    time   { scoreTime(regions, truth_labels.size(), task.attempt) }
    // Retry on ANY failure, not on the signal range. An OOM kill inside the container was
    // observed arriving as exit status 1 -- the log said `Killed`, the wrapper reported 1 --
    // so the 128..143 test never fired, the strategy fell through to `finish`, and one dead
    // arm cancelled the run with no metrics written for the other 829. A batched task is
    // too expensive to lose to a mis-reported exit code, and the memory doubles on each
    // attempt (up to score_memory_retry_max), so a retry is a different run rather than the
    // same one again. A deterministic script error costs three cheap re-runs, because the
    // script parses its manifest and truth table before it scores anything.
    errorStrategy { task.attempt <= 3 ? 'retry' : 'finish' }
    maxRetries 3
    publishDir "${scoringOutdir()}/calls",   mode: 'copy', pattern: '*.calls.parquet'
    publishDir "${scoringOutdir()}/metrics", mode: 'copy', pattern: '*.metrics.parquet'
    publishDir "${scoringOutdir()}/curves",  mode: 'copy', pattern: '*.curve.parquet'

    // truths and domain_maps are parallel lists, index-aligned with truth_labels. They are
    // staged into numbered directories because every truth arm names its per-species map
    // <species>_domain_map.parquet, so three of them in one task collide: Nextflow refuses
    // the task outright with "input file name collision" rather than renaming one. The
    // `truth*/*` form keeps each file's own name inside truth1/, truth2/, ... and the
    // script reads the staged path back off the variable, so nothing here has to predict
    // the on-disk name.
    input:
    tuple val(species), val(group), val(tools), val(variants), val(mya),
          path(regions, arity: '1..*'),
          val(truth_labels), path(truths, stageAs: 'truth*/*'),
          path(domain_maps, stageAs: 'map*/*'),
          path(covariates), path(identity), path(target_disorder),
          path(region_plddt), path(region_disorder)

    // Globs, because one task now writes a trio per arm. arity '1..*' for the same reason
    // it is on kmerseekIndex's chunk output: a glob emits a bare Path on a single match and
    // a List on several, and a species with one arm would otherwise break the collect.
    output:
    path "*.calls.parquet",   arity: '1..*', emit: calls
    path "*.metrics.parquet", arity: '1..*', emit: metrics
    path "*.curve.parquet",   arity: '1..*', emit: curve

    script:
    // The manifest is built from the STAGED paths, not from the channel's originals. If two
    // arms ever shipped a file of the same name Nextflow would rename one on staging, and a
    // manifest written from the original names would then point at the wrong file.
    //
    // interval-semantics and dedup-fragments used to be decided here per tool. They now live
    // in evaluate_domain_calls.score_one, because a manifest row carries only the tool name
    // and the policy has to be derived from it in exactly one place.
    // Same sentinel dance as --identity and --target-disorder above: absent tables become
    // an empty flag rather than a null path, which Nextflow cannot stage.
    def rplddt_arg = region_plddt.name  == 'NO_REGION_PLDDT'
        ? "" : "--region-plddt ${region_plddt}"
    def rdis_arg   = region_disorder.name == 'NO_REGION_DISORDER'
        ? "" : "--region-disorder ${region_disorder}"
    def tdis_arg = target_disorder.name == 'NO_DISORDER' ? ""
                   : "--target-disorder ${target_disorder}"
    // Rendered byte-for-byte as the old literal when mya is set, so every arm already
    // scored keeps its task hash. Empty for a species with no sourced divergence time:
    // evaluate_domain_calls.py defaults --species-mya to None and the report's divergence
    // panels skip a null, where "null" as a float would abort the task.
    def mya_arg = mya != null ? "--species-mya  ${mya}" : ""
    def manifest_rows = [tools, variants, regions].transpose()
        .collect { t, v, r -> "${t}\t${v}\t${r}" }.join("\n")
    // Same rule for the truth sets: built from the STAGED paths, index-paired with the
    // labels. One row per truth set, read by the shell loop below.
    def truth_rows = [truth_labels, truths, domain_maps].transpose()
        .collect { ts, t, m -> "${ts}\t${t}\t${m}" }.join("\n")
    """
    cat > manifest.tsv << 'MANIFEST_EOF'
${manifest_rows}
MANIFEST_EOF

    cat > truth_sets.tsv << 'TRUTH_EOF'
${truth_rows}
TRUTH_EOF

    echo "scoring \$(wc -l < manifest.tsv) arms for ${species} against " \\
         "\$(wc -l < truth_sets.tsv) truth sets"

    # One pass per truth set over the SAME staged region files. The first pass pays the
    # read; the rest are served out of the page cache the first one filled, which is the
    # whole point of putting them in one task. Sequential on purpose: the passes would
    # otherwise contend for the memory sized for a single arm.
    while IFS=\$'\\t' read -r truth_set truth domain_map; do
        [ -n "\$truth_set" ] || continue
        echo "  truth set \$truth_set"
        evaluate_domain_calls.py \\
            --manifest     manifest.tsv \\
            --species      ${species} \\
            --query-species ${params.query_species} \\
            ${mya_arg} \\
            --truth        "\$truth" \\
            --domain-map   "\$domain_map" \\
            --covariates   ${covariates} \\
            --identity     ${identity} \\
            ${rplddt_arg} ${rdis_arg} \\
            ${tdis_arg} \\
            --min-overlap  ${params.min_overlap} \\
            --transfer-mode ${params.transfer_mode} \\
            --strict-iou   ${params.strict_iou} \\
            --dedup-transfer-modes ${(params.dedup_transfer_modes as List).join(',')} \\
            --truth-set    "\$truth_set" < /dev/null
    done < truth_sets.tsv
    """
}

process scoreHmmscanCeiling {
    /*
     * The annotation ceiling: human queries against Pfam-A directly, no target proteome.
     *
     * Deliberately NOT stratified by identity, and that is why there is no --identity here
     * while scoreDomainCalls has one. That axis is percent identity between a human domain
     * instance and its closest same-family domain IN A GIVEN TARGET PROTEOME, so the
     * identity table is per species and scoreDomainCalls joins it on species. This row is
     * scored once with --species all because hmmscan reads no target proteome at all, so
     * there is no species whose table applies and no principled way to pick one of the
     * nine. Attaching an arbitrary species' identity would stratify the ceiling by, say,
     * human-to-mouse divergence while labelling the row `all`.
     *
     * The consequence is that the ceiling has no rows on the identity axis, so it is
     * absent from the gray-zone sections rather than plotted at a made-up stratum. Passing
     * the NO_IDENTITY sentinel instead would produce the same numbers, but it would say
     * "this run skipped identity", which is a different and untrue statement.
     *
     * evaluate_domain_calls.py already treats --identity as optional: it defaults to None
     * and attach_identity() fills stratum_identity with nulls, the same path the sentinel
     * takes. Until 2026-08-26 the script body interpolated ${identity}, which the input
     * block never declared -- latent because Groovy only resolves it when the process
     * actually executes, and this arm was reached for the first time once the ProstT5 arm
     * was skipped on local runs.
     */
    tag "hmmscan ceiling"
    label 'python'
    publishDir "${params.outdir}/calls",   mode: 'copy', pattern: '*.calls.parquet'
    publishDir "${params.outdir}/metrics", mode: 'copy', pattern: '*.metrics.parquet'
    publishDir "${params.outdir}/curves",  mode: 'copy', pattern: '*.curve.parquet'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(tool), path(regions), path(truth), path(covariates)

    output:
    path "hmmscan.direct.all.calls.parquet",   emit: calls
    path "hmmscan.direct.all.metrics.parquet", emit: metrics
    path "hmmscan.direct.all.curve.parquet",   emit: curve

    script:
    """
    evaluate_domain_calls.py \\
        --regions      ${regions} \\
        --tool         hmmscan \\
        --variant      direct \\
        --species      all \\
        --truth        ${truth} \\
        --direct-annotation \\
        --covariates   ${covariates} \\
        --min-overlap  ${params.min_overlap} \\
        --strict-iou   ${params.strict_iou} \\
        --calls-out    hmmscan.direct.all.calls.parquet \\
        --metrics-out  hmmscan.direct.all.metrics.parquet \\
        --curve-out    hmmscan.direct.all.curve.parquet
    """
}

process hpBpeBoundary {
    /*
     * Segmentation agreement between ProtBERTa_2's learned HP tokens and Pfam domain
     * boundaries, per HP alphabet, against a length- and composition-matched shuffled null.
     *
     * No new container: the script is stdlib plus polars, both already in the image the
     * `python` label binds. The tokenizer arrives as a staged path rather than being
     * downloaded here, because compute nodes have no outbound internet -- the same reason
     * prostt5Weights is fetched on a login node by `make prostt5-weights`.
     *
     * Published, not stored. It costs ~30 s of CPU and its output is one small JSON, so
     * a storeDir would buy nothing and would add a cache entry to keep coherent with the
     * tokenizer it was computed from.
     */
    tag "hp-bpe boundary"
    label 'python'
    publishDir "${params.outdir}/diagnostics", mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple path(tokenizer), path(fasta), path(annotations)

    output:
    path "hp_bpe_boundary.json"

    script:
    """
    hp_bpe_boundary_diagnostic.py \\
        --fasta        ${fasta} \\
        --annotations  ${annotations} \\
        --tokenizer    ${tokenizer} \\
        --max-proteins ${params.bpe_max_proteins} \\
        --n-null       ${params.bpe_null_replicates} \\
        --tolerance    ${params.bpe_tolerance} \\
        --out          hp_bpe_boundary.json
    """
}


process aggregateMetrics {
    label 'python'
    publishDir scoringOutdir(), mode: 'copy'

    // Cluster kills only, then `finish` -- see retryOnKill.
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    path 'metrics/*'
    path 'curves/*'

    output:
    path "all_domain_metrics.parquet", emit: metrics
    path "all_domain_metrics.csv",     emit: csv
    path "all_domain_curves.parquet",  emit: curves

    script:
    """
    aggregate_domain_metrics.py ${params.allow_dead_arms ? '--allow-dead-arms' : ''} \\
        ${params.allow_thin_targets ? '--allow-thin-targets' : ''} \\
        metrics curves \\
        all_domain_metrics.parquet all_domain_metrics.csv all_domain_curves.parquet
    """
}

process buildMultiqcInputs {
    /*
     * Metrics, curves and the Nextflow trace in; one *_mqc.json per report section out.
     *
     * The trace is read live rather than reconstructed: Nextflow appends a row as each
     * task completes, so by the time this runs every search and scoring task is already
     * recorded. The only rows missing are this task's own and the report task after it,
     * which is why the run-totals section says it counts tasks, not elapsed clock time.
     *
     * The trace cannot see the kmerseek arm, though. It is the only arm on storeDir, and a
     * store hit runs no task and writes no row, so those timings arrive separately as the
     * records kmerseekSearch wrote into its own store. Staged as inputs rather than read
     * from params.outdir directly: under Apptainer only staged paths are bound into the
     * container, so a script reaching into the results directory would find nothing there.
     */
    tag "multiqc inputs"
    label 'python'
    publishDir "${scoringOutdir()}/multiqc", mode: 'copy'

    // The report is the last thing a run does, after every search and every scoring task
    // has already succeeded. Failing the whole run over a plot would throw away a finished
    // sweep, so inside the pipeline this arm is allowed to fail and the run still ends
    // green -- the metrics parquets are published either way.
    //
    // In a `-entry report` run the report IS the work, so there it must fail loudly.
    // params.report_trace is set only by that entry, which makes it the discriminator.
    errorStrategy { params.report_trace ? 'terminate' : 'ignore' }


    input:
    tuple path(metrics), path(curves), path(trace), path(human_fasta), path(bpe)
    // The data-flow diagram module every report in the repository shares. Staged rather
    // than imported from ../shared by path: under Apptainer only staged paths are bound
    // into the container, and the report script finds it through PYTHONPATH below.
    path flow_module, stageAs: 'flow_diagram.py'
    path explainers_module, stageAs: 'metric_explainers.py'
    path kmerseek_timings, stageAs: 'kmerseek_timings/*'
    // stageAs with a bare `*`, so every file keeps its own name. That is not cosmetic:
    // spectrum.<species>.<alphabet>.k<ksize>.lc<true|false>.csv.gz carries the species and
    // the low-complexity arm ONLY in the filename -- the CSV body holds moltype, ksize,
    // occurrences and n_kmers and nothing else -- so a rename loses two of the four axes.
    path kmerseek_spectra, stageAs: 'spectra/*'

    output:
    path "multiqc_in", emit: sections

    script:
    def primary = params.multiqc_primary_truth
        ? "--primary-truth ${params.multiqc_primary_truth}" : ""
    // Quoted: the label is a phrase with spaces and an apostrophe is possible.
    def query_set = params.query_set_label
        ? "--query-set \"${params.query_set_label.replace('"', '\\"')}\"" : ""
    // The BPE panel is a side measurement no search produced, so its absence is normal.
    // The sentinel keeps this process's input signature fixed either way.
    def bpe_arg = bpe.name == 'NO_BPE' ? "" : "--bpe-boundary ${bpe}"
    // `|| true` because grep exits 1 on no match, which set -e would turn into a task
    // failure reported as a missing output rather than as an empty FASTA.
    //
    // This count is n_queries_all -- every sequence in the human FASTA -- and it is the
    // denominator for every arm's queries/s, kmerseek included. It is NOT n_queries_ref,
    // the FoldSeek-intersected subset the accuracy sections use, and the two must never
    // be swapped: dividing one arm by one and another by the other would put tools on
    // silently different axes in the same scatter.
    //
    // The timings directory does not exist when the sweep produced no records (a run with
    // --skip_kmerseek, or one whose store predates the timings output), which the script
    // treats as "no kmerseek rows" rather than as an error. The spectra directory is the
    // same: load_spectra returns empty and the section is skipped, so --spectra always
    // being passed does not make the spectra a required input.
    """
    set -euo pipefail
    export PYTHONPATH="\$PWD\${PYTHONPATH:+:\$PYTHONPATH}"
    n_queries=\$(grep -c '^>' ${human_fasta} || true)

    build_multiqc_inputs.py \\
        --metrics      ${metrics} \\
        --curves       ${curves} \\
        --trace        ${trace} \\
        --kmerseek-timings kmerseek_timings \\
        --spectra      spectra \\
        --n-queries    \${n_queries} \\
        --max-tools    ${params.multiqc_max_tools} \\
        --max-lines    ${params.multiqc_max_lines} \\
        --top-kmerseek ${params.multiqc_top_kmerseek} \\
        --outdir       multiqc_in ${primary} ${bpe_arg} ${query_set}
    """
}


process multiqcReport {
    /*
     * Pinned by digest like every other third-party image. `make prefetch-images` builds
     * its pull list by grepping these container lines out of this file, so declaring the
     * image here rather than in nextflow.config is what gets it cached on the cluster.
     * multiqc 1.35, for Methods.
     */
    tag "multiqc"
    container 'quay.io/biocontainers/multiqc@sha256:b65e3fe879df27b92334dda0fd987a6e21bdee09a2848551d4f287099a93b7ac'
    publishDir scoringOutdir(), mode: 'copy'

    // The report is the last thing a run does, after every search and every scoring task
    // has already succeeded. Failing the whole run over a plot would throw away a finished
    // sweep, so inside the pipeline this arm is allowed to fail and the run still ends
    // green -- the metrics parquets are published either way.
    //
    // In a `-entry report` run the report IS the work, so there it must fail loudly.
    // params.report_trace is set only by that entry, which makes it the discriminator.
    errorStrategy { params.report_trace ? 'terminate' : 'ignore' }


    input:
    tuple path(sections), path(mqc_config)

    output:
    path "qfo_pfam_region_multiqc.html",       emit: report
    path "qfo_pfam_region_multiqc_data",       emit: data
    path "qfo_pfam_region_multiqc_plots",      emit: plots

    script:
    // Compute nodes here have no outbound internet, so the update check has nothing to
    // reach and only costs a timeout. MPLCONFIGDIR keeps matplotlib's cache inside the
    // task dir; under Apptainer $HOME can be read-only and the plot export needs it.
    """
    set -euo pipefail
    export MPLCONFIGDIR=\$PWD/.mplconfig

    # report_header.yaml is the run-in-six-lines block under the title, written by
    # build_multiqc_inputs.py from the metrics; a later --config adds to the earlier one.
    multiqc ${sections} \\
        --config ${mqc_config} \\
        \$( [ -f ${sections}/report_header.yaml ] && echo --config ${sections}/report_header.yaml ) \\
        --filename qfo_pfam_region_multiqc.html \\
        --outdir . \\
        --no-version-check \\
        --no-ansi \\
        --force
    """
}


// ===========================================================================
// WORKFLOW
// ===========================================================================

workflow {

    if (!(params.transfer_mode in ['span', 'projected'])) {
        error "--transfer_mode must be span or projected, not '${params.transfer_mode}'"
    }
    log.info "  transfer: ${params.transfer_mode} -- scores go to ${scoringOutdir()}"

    def human_fasta = file("${params.qfo_dir}/${QUERY.subdir}/${QUERY.proteome}_${QUERY.taxon}.fasta")
    if (!human_fasta.exists()) error "Missing query FASTA: ${human_fasta}"
    if (params.cross_species) {
        ([QUERY] + SPECIES).each { sp ->
            if (!file("${params.annotations}/${sp.label}_pfam_domains.parquet").exists())
                error "No Pfam truth for ${sp.label}; this pair cannot be scored"
        }
    }
    if (params.cross_species) {
        def identity = [query_species: params.query_species,
            query_sha256: CrossSpecies.sha256(human_fasta),
            query_truth_sha256: CrossSpecies.sha256(file("${params.annotations}/${QUERY.label}_pfam_domains.parquet")),
            image: params.kmerseek_image, pr_same_from: params.pr_same_from,
            search_settings: [extend: params.kmerseek_extend, exact_flags: params.kmerseek_exact_flags,
                threshold: params.threshold, min_shared_kmers: params.min_shared_kmers,
                max_query_pvalue: params.max_query_pvalue, min_region_score: params.min_region_score],
            targets: SPECIES.collect { sp ->
                [species: sp.label,
                 fasta_sha256: CrossSpecies.sha256(file("${params.qfo_dir}/${sp.subdir}/${sp.proteome}_${sp.taxon}.fasta")),
                 truth_sha256: CrossSpecies.sha256(file("${params.annotations}/${sp.label}_pfam_domains.parquet"))]
            }]
        CrossSpecies.check(file(params.outdir), identity)
    }
    def annotations = file(params.annotations)

    // Every DB_CACHE entry is named after its label, and the midi and full runs share one
    // cache on purpose: the TARGET databases are identical between them, which is the
    // entire point of --db_cache. The HUMAN entry is not identical. midi queries 964 chr6
    // proteins and the full run queries 19_696, and both were writing `human_mmdb`,
    // `human_fsdb`, `human_prostt5` and `human.bca` to the same paths in ../results.
    // Whichever ran first won and the other silently reused it, so kmerseek read the
    // correct query FASTA while every database-backed baseline read the other run's --
    // a difference that lands entirely on the baselines' side of the comparison.
    //
    // Keying the human label by a digest of the query FASTA keeps every target database
    // fully shared while giving each query set its own entry. Derived from the file rather
    // than from a --midi/--full flag, because a flag can be passed wrong and this cannot.
    //
    // Written without an explicit byte[] buffer: Nextflow's strict parser rejects array
    // type declarations, and a parse error there stops it analysing the rest of the file,
    // so the mistake hides every other lint finding behind it.
    def digestOf = { f ->
        java.security.MessageDigest.getInstance('MD5')
            .digest(f.bytes)
            .encodeHex().toString().take(8)
    }
    def HUMAN_LABEL = "${params.query_species}-${digestOf(human_fasta)}"
    log.info "  query set: ${human_fasta.name} -> cache label ${HUMAN_LABEL}"

    // Structure download as SLURM jobs. A standalone entry: it does the download and
    // nothing else, because the download must finish before the structure arms can run
    // and there is no point holding a whole pipeline open while ~60 GB transfers.
    if (params.fetch_structures) {
        def acc_dir = file("${params.structures}/_accessions")
        if (!acc_dir.exists()) {
            error "no accession lists at ${acc_dir} -- run `make structure-lists` first"
        }
        fetch_in = Channel.fromList(
            (SPECIES*.label + ['human']).collect { tuple(it, acc_dir) }
        )
        fetchStructures(fetch_in).subscribe { sp, log_file ->
            log.info "structures fetched: ${sp}"
        }
        return
    }

    // (label, fasta) for the 9 target species
    species_ch = Channel.fromList(
        SPECIES.collect { s ->
            tuple(s.label, file("${params.qfo_dir}/${s.subdir}/${s.proteome}_${s.taxon}.fasta"))
        }
    )

    // ---- ground truth + query covariates ----
    truth_out = buildDomainTruth(annotations)

    // Optional inputs are passed as sentinel files rather than nulls: Nextflow cannot
    // stage a null path, and a sentinel keeps the process signature fixed whether or not
    // the file exists.
    def optional_or = { pathStr, sentinel ->
        pathStr && file(pathStr).exists() ? file(pathStr) : file("${projectDir}/assets/${sentinel}")
    }
    // Sequence-based disorder, computed from the query FASTA before covariates are built.
    // Optional like every other covariate source: when skipped, the sentinel keeps
    // buildQueryCovariates' signature fixed and the disorder_seq stratum is simply absent
    // from the metrics, which the report already handles by not drawing that section.
    // Every proteome: the human query keyed by its query-set digest, and each target by
    // its own label so the entry is shared between the midi and full runs.
    disorder_all = params.skip_metapredict
        ? Channel.empty()
        : proteomeDisorder(
              Channel.of(tuple(HUMAN_LABEL, human_fasta)).mix(species_ch)
          )
    // Covariates take the human one; the target entries are published for the target-side
    // axis and for anyone plotting proteome disorder directly.
    disorder_ch = params.skip_metapredict
        ? Channel.value(file("${projectDir}/assets/NO_DISORDER"))
        : disorder_all.filter { it.name.startsWith("${HUMAN_LABEL}.") }

    // Written by make_mini_testset.py next to the annotations it subsets, so it is found
    // from params.annotations rather than needing its own param. Absent for the
    // full-proteome run, where there is only one bucket and the label carries no
    // information.
    def query_sets_file = optional_or("${params.annotations}/query_sets.tsv", 'NO_QUERY_SETS')
    cov_in = truth_out.truth.combine(disorder_ch).map { t, dis ->
        tuple(t,
              optional_or(params.cross_species ? null : params.hgnc_file,  'NO_HGNC'),
              optional_or(params.cross_species ? null : params.omega_file, 'NO_OMEGA'),
              file("${params.structures}/${params.query_species}").exists()
                  ? file("${params.structures}/${params.query_species}")
                  : file("${projectDir}/assets/NO_STRUCTURES"),
              dis,
              query_sets_file)
    }
    cov_out    = buildQueryCovariates(cov_in)
    covariates = cov_out.covariates

    // The region-level twins of the two protein-level disorder axes. Published for the
    // report to read; nothing downstream stages them, so they add no task dependencies.
    region_disorder = params.skip_metapredict
        ? Channel.empty()
        : humanRegionDisorder(truth_out.truth.map { t -> tuple(human_fasta, t) }).regions

    // One entry per truth set: (label, truth_parquet, species->map channel). Scoring runs
    // once per set, so every metric row says which truth it was measured against.
    def map_of = { maps -> maps.flatten()
        .map { m -> tuple(m.name.replaceAll(/_domain_map\.parquet$/, ''), m) } }

    truth_sets = Channel.of(tuple("pfam", 1))
        .combine(truth_out.truth)
        .map { label, _i, t -> tuple(label, t) }
    map_ch = map_of(truth_out.maps).map { sp, m -> tuple("pfam", sp, m) }

    // Every DB-once arm below follows hhblitsBuildDB: one channel carrying human plus
    // every target, built once each under storeDir, then combined for the pairwise search.
    // storeDir forbids a tuple output, so each process emits a bare directory and the label
    // comes back off its name.
    def label_dbs = { ch, suffix -> ch.map { d -> tuple(d.name - suffix, d) } }

    // Pre-built truth sets, added when their directory is present. Each contributes a
    // human_*_truth.parquet plus per-species *_domain_map.parquet, the same shape as the
    // Pfam arm, so scoring runs against them unchanged. The human truth goes through
    // restrictTruthToQueries first: it was built from the full annotations, and only the
    // proteins this run searched belong in a recall denominator.
    prebuilt_truth = Channel.empty()
    def add_prebuilt = { label, dir ->
        if (!dir) return
        def d = file(dir)
        if (!d.exists()) {
            log.warn "--${label}_dir points at ${dir}, which does not exist -- skipping " +
                     "that truth arm. Build it with `make ${label}-truth`."
            return
        }
        def t = file("${dir}/human_${label}_truth.parquet")
        if (!t.exists()) {
            log.warn "no human_${label}_truth.parquet under ${dir} -- skipping"
            return
        }
        prebuilt_truth = prebuilt_truth.mix(Channel.of(tuple(label, t)))
        map_ch = map_ch.mix(
            Channel.fromList(
                d.listFiles().findAll { it.name.endsWith('_domain_map.parquet') }
                 .collect { tuple(label, it.name.replaceAll(/_domain_map\.parquet$/, ''), it) }
            )
        )
    }

    if (params.swissprot_dat && file(params.swissprot_dat).exists()) {
        sprot = buildSwissprotTruth(
            Channel.of(tuple(file(params.swissprot_dat), annotations))
        )
        truth_sets = truth_sets.mix(
            Channel.of(tuple("swissprot", 1)).combine(sprot.truth)
                .map { label, _i, t -> tuple(label, t) }
        )
        // A proteome with no reviewed Swiss-Prot entries still gets a
        // <species>_domain_map.parquet, with the right columns and no rows, because the
        // script writes one per annotated species. Scoring refuses an empty map on purpose
        // (evaluate_domain_calls.py, "empty domain map"): for Pfam it means the target
        // annotation was never built, and the scorer has no way to tell that apart from a
        // proteome nobody has curated. On the 77-species run pramorum and loculatus had
        // n_features 0, scoreDomainCalls failed on both, and the `finish` that followed
        // stopped every scoring task that had not started yet.
        //
        // The gate lives here rather than in either script because buildSwissprotTruth's
        // outputs are inputs to hundreds of cached scoring tasks, and a bin/ script named
        // in a task's command is part of that task's hash. Dropping the species from the
        // channel changes only its own tasks' inputs. truth_bundle gathers whatever maps
        // a species has, so a dropped species is scored against Pfam alone, the same way
        // a species with no pfamn map already is.
        sprot_features = sprot.summary.map { f ->
            new groovy.json.JsonSlurper().parseText(f.text)
                .findAll { _k, v -> v instanceof Map && v.containsKey('n_features') }
                .collectEntries { k, v -> [k, v.n_features] }
        }
        map_ch = map_ch.mix(
            map_of(sprot.maps).combine(sprot_features)
                .filter { sp, _m, n_features ->
                    def keep = (n_features[sp] ?: 0) > 0
                    if (!keep) {
                        log.warn "swissprot arm skipped for ${sp}: the proteome has no " +
                                 "reviewed Swiss-Prot entries, so its domain map has no " +
                                 "rows and scoring it would publish an all-zero result. " +
                                 "It is scored against the other truth sets only."
                    }
                    keep
                }
                .map { sp, m, _n -> tuple("swissprot", sp, m) }
        )
    } else {
        log.warn "swissprot_dat not found (${params.swissprot_dat}) -- running without the " +
                 "Swiss-Prot truth arm. Pfam is circular with the profile baselines; see README."
    }

    add_prebuilt("pfamn", params.pfamn_dir)
    add_prebuilt("mcsa", params.mcsa_dir)

    // A truth set with no rows on this run's queries is dropped rather than scored: every
    // recall would be 0/0. M-CSA covers 95 human proteins, so a small query set can miss
    // all of them. Dropping it from truth_sets is enough, because truth_bundle joins the
    // maps to truth_sets and a map with no partner falls out of that join.
    truth_sets = truth_sets.mix(
        restrictTruthToQueries(prebuilt_truth, annotations)
            .filter { label, _t, summary ->
                def n = new groovy.json.JsonSlurper().parseText(summary.text).after.n_regions
                if (n == 0) {
                    log.warn "${label} truth has no rows on this run's query proteins -- " +
                             "that truth set is not scored in this run"
                }
                n > 0
            }
            .map { label, t, _s -> tuple(label, t) }
    )

    // ---- twilight-zone axis: per-domain-pair percent identity ----
    // Off by default only if explicitly skipped; it is the axis claim 1 is stated on.
    identity_ch = Channel.empty()
    if (!params.skip_identity) {
        // One invocation, mixed inputs. A DSL2 process cannot be called twice in the same
        // workflow, so query and target extraction share a call and are split afterwards
        // on the label.
        dom_in = truth_out.truth
            .map { t -> tuple(params.cross_species ? HUMAN_LABEL : "human", t, human_fasta) }
            .mix(
                // Restrict to the species this run targets. map_ch carries a map
                // for every species in the annotations directory, a superset of SPECIES
                // whenever --target_species narrows the run -- looking one of those up
                // returned null and died on `.subdir`.
                map_ch.filter { ts, sp, _m -> ts == "pfam" && SPECIES*.label.contains(sp) }
                      .map { _ts, sp, m ->
                          def info = SPECIES.find { it.label == sp }
                          tuple(sp, m,
                                file("${params.qfo_dir}/${info.subdir}/${info.proteome}_${info.taxon}.fasta"))
                      }
            )
        dom_fa     = extractDomainSequences(dom_in)
        human_dom  = dom_fa.filter { label, _fa -> label == (params.cross_species ? HUMAN_LABEL : "human") }.map { _l, fa -> fa }
        target_dom = dom_fa.filter { label, _fa -> label != (params.cross_species ? HUMAN_LABEL : "human") }

        dom_dbs   = label_dbs(mmseqsDomainDb(dom_fa.map { l, fa -> tuple("${l}_domains", fa) }),
                              '_domains_mmdb')
        human_ddb = dom_dbs.filter { l, _d -> l == (params.cross_species ? HUMAN_LABEL : 'human') }.map { _l, d -> d }
        target_ddb = dom_dbs.filter { l, _d -> l != (params.cross_species ? HUMAN_LABEL : 'human') }

        identity_ch = parseIdentity(
            domainIdentity(target_ddb.combine(human_ddb)
                                     .map { sp, tdb, qdb -> tuple(sp, qdb, tdb) })
        )
    }



    // Which targets will actually be SCORED. buildDomainTruth writes one
    // <species>_domain_map.parquet per *_pfam_domains.parquet it finds in
    // params.annotations, and score_grouped below joins each group to that species'
    // truth_bundle with `combine(..., by: 0)` -- an INNER join on species. A target with no
    // annotation table therefore gets searched by every arm and scored by none, which is a
    // supported state: botryllus has no Pfam annotations and is in the run to be searched.
    // The join moved after the grouping when the truth sets were bundled into one task;
    // an unannotated species now forms a group and is dropped there instead of never
    // reaching one, which costs nothing and drops exactly the same arms.
    //
    // Read from the same directory buildDomainTruth globs, so the two cannot disagree. This
    // is a plain directory listing at workflow-definition time, before any channel runs.
    // A directory that does not exist yet falls back to "assume all annotated", which is
    // exactly what this counted before the check existed -- params.annotations for
    // run-midi-plus is written by make_mini_testset.py, and a config-only invocation such
    // as `nextflow config` or -preview never runs it.
    def annotated = annotations.exists()
        ? (files("${params.annotations}/*_pfam_domains.parquet")*.name
               .collect { it - '_pfam_domains.parquet' } as Set)
        : (SPECIES*.label as Set)
    def unscored = SPECIES*.label.findAll { !annotated.contains(it) }
    if (unscored) {
        log.info "  targets searched but NOT scored: ${unscored.join(', ')} -- no " +
                 "*_pfam_domains.parquet in ${params.annotations}, so buildDomainTruth " +
                 "writes no domain map and score_in joins them out. Every sequence arm " +
                 "and ProstT5 still search them (ProstT5 predicts 3Di from sequence, so " +
                 "it needs no structures); the structure arms run only for targets with " +
                 "staged structures, and report which below."
    }

    // ---- kmerseek: alphabet x ksize x species ----
    // How many (tool, variant) arms each species will produce. scoreDomainCalls groups by
    // (species, scoring group) -- the truth set is no longer part of the key, since one
    // task scores them all -- and groupTuple cannot emit a group until it knows the group
    // is complete: without a size it waits for the WHOLE channel to close, which means no
    // scoring starts until the last kmerseek search finishes.
    //
    // The count is accumulated at the same lines that build the arms, not re-derived from
    // the skip flags afterwards. A second expression restating "phmmer plus jackhmmer plus
    // two mmseqs variants unless bench_only" is a thing that drifts from the code it
    // describes, and the failure is silent in both directions: too high and the group never
    // emits, too low and it emits early and scores a species on a subset of its arms.
    //
    // It is per species, not one number, because the structure arms only run for species
    // that have structures. groupKey carries a size per key, which is what makes that
    // expressible at all.
    // Keyed by [species, scoring group] now, not by species: the group is what groupKey
    // has to size. A key that was never counted reads 0 through withDefault, which means
    // "released when the channel closes" via remainder: true below -- the same safety net
    // an over-count already had.
    def arms_per_group = [:].withDefault { 0 }
    def countArm = { List labels, String group, int n ->
        // A zero count is a group that does not exist -- an arm switched off by
        // --gpu_benchmark, say -- so it must not be entered. withDefault would otherwise
        // create the key and the startup line would report tasks that never run.
        if (n <= 0) return
        // Unannotated targets are filtered HERE rather than at the call sites, so the
        // startup line reports what will be scored without a second expression restating
        // the arm list -- the same reason the count is accumulated beside the arms.
        labels.findAll { annotated.contains(it) }
              .each { arms_per_group[[it, group]] += n }
    }

    kmerseek_regions = Channel.empty()
    // Per-task timings for the report. Separate from the trace because this arm is on
    // storeDir: a store hit runs no task and Nextflow records nothing for it.
    kmerseek_timings = Channel.empty()
    // One k-mer frequency spectrum per combo, for the report's spectra section. Same
    // storeDir reasoning as the timings above, and empty on a run that skips kmerseek.
    kmerseek_spectra = Channel.empty()
    // --gpu_benchmark implies --skip_kmerseek. It measures the baselines' GPU path, and
    // forgetting the flag would queue the 3294-job sweep behind a timing run.
    if (!params.skip_kmerseek && !params.gpu_benchmark) {
        // Which alphabets this run sweeps. Default is the matrix; --kmerseek_encodings
        // picks rows out of it BY NAME and keeps each row's kmin..kmax, so an alphabet
        // scoped in this way is swept over exactly the ksizes the full sweep would have
        // given it. The lookup is against KNOWN_ENCODINGS, which is how the out-of-sweep
        // alphabets in EXTRA_ENCODINGS become reachable without being in the default.
        //
        // Named encodings are de-duplicated at the combo level a few lines down, which
        // catches `--kmerseek_encodings gbmr4,gbmr4` along with every other way of asking
        // for one store entry twice.
        def selected_encodings = params.kmerseek_encodings
            ? params.kmerseek_encodings.tokenize(',').collect { name ->
                  def enc = name.trim()
                  def known = KNOWN_ENCODINGS.find { it[0] == enc }
                  if (!known) {
                      error "Unknown encoding '${enc}' in --kmerseek_encodings. " +
                            "Known: ${KNOWN_ENCODINGS*.get(0).join(', ')}"
                  }
                  known
              }
            : (params.kmerseek_extra_encodings ? ALL_ENCODINGS + EXTRA_ENCODINGS
                                               : ALL_ENCODINGS)

        // An explicit combo list overrides the matrix entirely, --kmerseek_encodings
        // included: it names ksizes itself, so there is nothing left of the row to keep.
        // The label is derived from the CLI flag the same way ALL_ENCODINGS does it, so
        // output filenames and the per-combo memory sizing keep working unchanged.
        def combos = params.kmerseek_combos
            ? params.kmerseek_combos.tokenize(',').collect { spec ->
                  def (enc, k) = spec.trim().split(':')
                  def known = KNOWN_ENCODINGS.find { it[0] == enc }
                  if (!known) {
                      error "Unknown encoding '${enc}' in --kmerseek_combos. Known: ${KNOWN_ENCODINGS*.get(0).join(', ')}"
                  }
                  tuple(enc, known[1], k.toInteger())
              }
            : selected_encodings.collectMany { cli_flag, label, kmin, kmax ->
                  (kmin..kmax).collect { k -> tuple(cli_flag, label, k) }
              }

        // Cross every alphabet x ksize with the low-complexity toggle. This is what
        // doubles the sweep, and it is the point: whether dropping low-complexity k-mers
        // helps is alphabet-dependent, so it has to be measured rather than chosen.
        combos = combos.collectMany { cli_flag, label, k ->
            (label == 'cys2' ? [true] : LC_TOGGLE).collect { lc -> tuple(cli_flag, label, k, lc) }
        }

        // Every combo becomes one kmerseekIndex store entry per species, named
        // <species>.<label>.k<ksize>.lc<lowcomp>.kmerseek.rocksdb. Species are unique by
        // construction -- SPECIES is a findAll over ALL_SPECIES, so `--target_species
        // chicken,chicken` still yields one chicken -- but the combo list is not: it comes
        // straight off `--kmerseek_combos` via tokenize(), which happily accepts
        // `wwmj5:16,wwmj5:16`. That builds two tasks pointing at ONE store entry, and the
        // loser dies at unstage with "Directory not empty".
        //
        // This needs no second pipeline and no concurrency to happen. A single run with a
        // repeated combo reproduces it exactly, even under maxForks 1 with the two tasks
        // running seconds apart, because Nextflow checks the store when it creates a task
        // and never re-checks: not when it dispatches it, and not on a retry.
        //
        // Erroring rather than quietly de-duplicating, for the same reason errorStrategy
        // here is 'finish' rather than 'ignore'. A silent dedup would also swallow the
        // case where a repeated combo is the SYMPTOM of a wrong list, and the run would
        // then report on fewer combos than were asked for without saying so.
        def dupCombos = combos
            .countBy { _cli, label, k, lc -> "${label}.k${k}.lc${lc}" }
            .findAll { _key, n -> n > 1 }*.key
        if (dupCombos) {
            error "Duplicate kmerseek combos: ${dupCombos.join(', ')}. Each names one " +
                  "index store entry per species, so a repeat puts two tasks on one entry " +
                  "and the second fails at unstage. Check --kmerseek_combos and " +
                  "--kmerseek_encodings for repeats."
        }
        // One key for a (target, combo) cell, shared by the store filter, the count and
        // the index/search rejoin below, so none of them can name a cell differently.
        def comboKey = { sp, lab, k, lc -> "${sp}|${lab}|${k}|${lc}".toString() }

        // Every cell the sweep will search: each target against each combo. Under
        // --kmerseek_stored_only this is cut down to the cells already in the store
        // BEFORE anything is counted or logged, so the arm counts and the startup line
        // describe the searches that will actually arrive.
        def cells = SPECIES*.label.collectMany { sp ->
            combos.collect { cli_flag, label, k, lc -> tuple(sp, cli_flag, label, k, lc) }
        }
        def skipped = []
        if (params.kmerseek_stored_only) {
            // The same path kmerseekSearch's storeDir and output name resolve to. An
            // ignored search leaves nothing here, so exists() is "finished".
            def stored = { sp, label, k, lc ->
                file("${params.outdir}/kmerseek/${params.query_species}_vs_${sp}.${label}.k${k}.lc${lc}.regions.parquet").exists()
            }
            (cells, skipped) = cells.split { sp, _cli, label, k, lc -> stored(sp, label, k, lc) }
            if (!cells) {
                error "--kmerseek_stored_only, but ${params.outdir}/kmerseek holds none of the " +
                      "${skipped.size()} searches this sweep names. The flag finishes a run " +
                      "that already searched; it cannot start one."
            }
        }
        def keep = cells.collect { sp, _cli, label, k, lc -> comboKey(sp, label, k, lc) } as Set

        // Spell out the query/target asymmetry at startup. "2 species" reading as
        // "yeast and ecoli, so where does ${params.query_species}_vs_ecoli come from" is a real confusion
        // this line exists to prevent.
        log.info """
        |  query   : ${QUERY.label} (${QUERY.proteome}) -- query proteome${SPECIES*.label.contains(params.query_species) ? ', and searched against itself as well' : ', and never listed as a target'}
        |  targets : ${SPECIES*.label.join(', ')}
        |  alphabet: ${combos.collect { it[1] }.unique().join(', ')}
        |  combos  : ${combos.size()} (alphabet x ksize x low-complexity on/off)
        |  searches: ${combos.size()} x ${SPECIES.size()} targets = ${combos.size() * SPECIES.size()}
        |            each named ${params.query_species}_vs_<target>, e.g. ${params.query_species}_vs_${SPECIES[0].label}
        |  spectra : one k-mer frequency spectrum per combo, published for plotting
        """.stripMargin()
        if (params.kmerseek_stored_only) {
            log.info "  --kmerseek_stored_only: ${cells.size()} searches are in the store, " +
                     "${skipped.size()} are not and will not run:\n" +
                     skipped.collect { sp, _cli, label, k, lc ->
                         "    ${params.query_species}_vs_${sp} ${label} k${k} lc${lc}"
                     }.join('\n')
        }

        // Counted per alphabet rather than in one lump, because that is the grain the
        // groups are keyed at. groupBy runs on the combo's own label -- the same field the
        // result filename carries and scoreGroup reads back out of it -- so the count and
        // the key cannot name different things. Per target as well, because under
        // --kmerseek_stored_only two targets can have finished different ksizes of one
        // alphabet.
        cells.groupBy { sp, _cli, label, _k, _lc ->
            [sp, params.score_group_by == 'alphabet' ? kmerseekGroup(label)
                                                     : scoreGroup("kmerseek", null)]
        }.each { key, cs -> countArm([key[0]], key[1], cs.size()) }
        // Which image each combo runs under. Keyed on the alphabet's canonical name, the
        // same field KNOWN_ENCODINGS is looked up by, so an alphabet cannot be in
        // EXTRA_ENCODINGS and still be handed the older image. Falls back to the one image
        // when --kmerseek_extra_image is unset, which is every run whose kmerseek build
        // already has the alphabets.
        def EXTRA_NAMES = EXTRA_ENCODINGS*.get(0) as Set
        def imageFor = { cli_flag ->
            (cli_flag in EXTRA_NAMES && params.kmerseek_extra_image)
                ? params.kmerseek_extra_image : params.kmerseek_image
        }
        kmerseek_in = species_ch.combine(Channel.fromList(combos))
            .filter { species, _fasta, _cli, label, ksize, lowcomp ->
                comboKey(species, label, ksize, lowcomp) in keep
            }
            .map { species, fasta, cli_flag, label, ksize, lowcomp ->
                def ka = extendPenalty(label)
                if (params.cross_species) {
                    def indexName = "${species}.${label}.k${ksize}.lc${lowcomp}" +
                        FitCache.indexSuffix(ka, ka ? extendXdrop(ka) : '', kaQueries(label, ksize), imageFor(cli_flag)) +
                        '.kmerseek.rocksdb'
                    CrossSpecies.checkIndex(file(KMERSEEK_INDEX_CACHE), indexName,
                        [target_sha256: CrossSpecies.sha256(fasta), image: imageFor(cli_flag),
                         pr_same_from: params.pr_same_from, exact_flags: params.kmerseek_exact_flags],
                        params.cross_readonly_indexes as boolean)
                }
                if (ka) {
                    def indexName = "${species}.${label}.k${ksize}.lc${lowcomp}" +
                        FitCache.indexSuffix(ka, extendXdrop(ka), kaQueries(label, ksize), imageFor(cli_flag)) +
                        '.kmerseek.rocksdb'
                    FitCache.checkSearch(java.nio.file.Paths.get("${params.outdir}/kmerseek"),
                        "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}",
                        FitCache.searchSettings(indexName, params.threshold, params.min_shared_kmers,
                            params.max_query_pvalue, params.min_region_score))
                } else {
                    // The parquet name does not say whether the search was extended, so a
                    // stored extended result must not be reused as an unextended one.
                    FitCache.checkUnextendedSearch(java.nio.file.Paths.get("${params.outdir}/kmerseek"),
                        "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}")
                }
                tuple(species, fasta, cli_flag, label, ksize, lowcomp, imageFor(cli_flag),
                      ka)
            }
        if (params.kmerseek_extend) {
            def labels = combos.collect { it[1] }.unique()
            log.info "  extension: ungapped, C per alphabet " +
                     labels.findAll { extendPenalty(it) }
                           .collect { "${it} ${extendPenalty(it)}" }.join(', ')
            def exact = labels.findAll { !extendPenalty(it) }
            if (exact) {
                log.info "  extension: no measured kappa, so exact regions and no E-value " +
                         "for ${exact.join(', ')}"
            }
        }
        idx_out = params.cross_readonly_indexes
            ? kmerseek_in.map { species, fasta, cli, label, k, lc, image, ka ->
                file("${KMERSEEK_INDEX_CACHE}/${species}.${label}.k${k}.lc${lc}" +
                    FitCache.indexSuffix(ka, ka ? extendXdrop(ka) : '', kaQueries(label, k), image) + '.kmerseek.rocksdb')
              }
            : kmerseekIndex(kmerseek_in)

        // Rejoin the index to the combo that produced it. kmerseekIndex emits a bare
        // directory so storeDir works, which drops the tuple -- the same trade the region
        // parquet already makes below -- so the key is rebuilt from the directory name and
        // joined back against the input channel. That recovers cli_flag and the target
        // FASTA size, neither of which survives in the name, without reparsing either out
        // of a filename that was never meant to carry them.
        combo_meta = kmerseek_in.map { species, fasta, cli_flag, label, ksize, lowcomp, image, ka ->
            tuple(comboKey(species, label, ksize, lowcomp),
                  species, cli_flag, label, ksize, lowcomp, fasta.size(), image, ka)
        }

        search_in = idx_out
            .map { d ->
                // The optional .ka-c<C> is the extension fit; see params.kmerseek_extend.
                def m = (d.name =~ /^(.+?)\.(.+)\.k(\d+)\.lc(true|false)(?:\.ka-c[0-9.]+(?:\.x[0-9.]+\.q\d+\.i[0-9a-f]{64})?)?\.kmerseek\.rocksdb$/)
                if (!m) error "cannot parse kmerseek index directory name: ${d.name}"
                tuple(comboKey(m[0][1], m[0][2], m[0][3], m[0][4]), d)
            }
            .join(combo_meta)
            .map { _key, d, species, cli_flag, label, ksize, lowcomp, target_bytes, image, ka ->
                if (ka) {
                    def settings = FitCache.searchSettings(d.name, params.threshold,
                        params.min_shared_kmers, params.max_query_pvalue, params.min_region_score)
                    FitCache.checkSearch(java.nio.file.Paths.get("${params.outdir}/kmerseek"),
                        "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}", settings)
                } else {
                    FitCache.checkUnextendedSearch(java.nio.file.Paths.get("${params.outdir}/kmerseek"),
                        "${params.query_species}_vs_${species}.${label}.k${ksize}.lc${lowcomp}")
                }
                tuple(species, cli_flag, label, ksize, lowcomp, target_bytes, d, human_fasta,
                      image, ka)
            }

        // Rebuild (species, tool, variant) from the filename. The process emits a bare
        // path so storeDir works; the name carries everything the tuple used to.
        ks_out = kmerseekSearch(search_in)
        kmerseek_timings = ks_out.timing
        // Rebuild (species, tool, variant) from the filename; the process emits bare paths
        // so storeDir works. The variant now carries the low-complexity setting, so the two
        // arms of the toggle are separate rows everywhere downstream rather than pooled.
        kmerseek_regions = ks_out.regions
            .map { pq ->
                def m = (pq.name.substring((params.query_species + "_vs_").size()) =~ /^(.+?)\.(.+)\.k(\d+)\.lc(true|false)\.regions\.parquet$/)
                if (!m) error "cannot parse kmerseek result filename: ${pq.name}"
                def lc = m[0][4] == 'true' ? 'lcTrue' : 'lcFalse'
                tuple(m[0][1], "kmerseek", "${m[0][2]}_k${m[0][3]}_${lc}", pq)
            }
        // Spectra are published for plotting and are not scored. The collectFile channel
        // is kept rather than discarded: it carries the same files with their names
        // intact, and the filename is the ONLY place the species and the low-complexity
        // arm are recorded -- the CSV body has just moltype, ksize, occurrences, n_kmers.
        // So these must reach the report un-renamed, which is why they are staged rather
        // than read out of params.outdir.
        kmerseek_spectra = ks_out.spectrum.collectFile(
            storeDir: "${params.outdir}/spectra", keepHeader: false
        )
    }

    // ---- baselines ----
    baseline_regions = Channel.empty()
    if (!params.skip_baselines) {
        // Which search modes each GPU-capable arm runs. A normal run does one of them;
        // --gpu_benchmark true does both, in one session against one set of databases, so
        // the per-task numbers are comparable without a cross-run correction.
        def search_modes = params.gpu_benchmark ? [false, true] : [params.gpu_search as boolean]

        // --gpu_benchmark narrows the baseline block to the two arms that HAVE a GPU path.
        // Running phmmer, jackhmmer, hhblits, reseek and folddisco again would add hours and
        // measure nothing: none of them accepts a GPU flag, checked against the pinned
        // binaries. See the note on params.gpu_benchmark.
        def bench_only = params.gpu_benchmark

        HMMER_SIZES['__queries__'] = human_fasta.countFasta()
        pair_ch = species_ch.map { species, fasta ->
            HMMER_SIZES[species] = fasta.size() / 1.0e6d
            tuple(species, fasta, human_fasta)
        }

        phmmer_out    = bench_only ? Channel.empty() : phmmerSearch(pair_ch)
        jackhmmer_out = bench_only ? Channel.empty() : jackhmmerSearch(pair_ch)
        countArm(SPECIES*.label, "hmmer3_phmmer",    bench_only ? 0 : 1)
        countArm(SPECIES*.label, "hmmer3_jackhmmer", bench_only ? 0 : 1)

        // Both variants share one pair of databases, so createdb runs once per proteome
        // rather than once per (variant, species).
        mm_dbs    = label_dbs(mmseqsDb(species_ch.mix(Channel.of(tuple(HUMAN_LABEL, human_fasta)))),
                              '_mmdb')
        mm_human  = mm_dbs.filter { l, _d -> l == HUMAN_LABEL }.map { _l, d -> d }
        mm_target = mm_dbs.filter { l, _d -> l != HUMAN_LABEL }

        // The padded copy is built only when a GPU mode is actually requested, and only for
        // targets: the GPU prefilter reads the query database unpadded. mm_target already
        // excludes the human entry, so nothing here has to know about HUMAN_LABEL.
        mm_gpu_target = search_modes.contains(true)
            ? label_dbs(mmseqsPaddedDb(mm_target), '_mmdb_gpu')
            : Channel.empty()

        // (species, tdb, qdb, gpu) for every mode, then crossed with the two mmseqs variants.
        mm_pairs = mm_target.combine(mm_human).map { sp, tdb, qdb -> tuple(sp, tdb, qdb, false) }
        if (search_modes.contains(true)) {
            mm_pairs = mm_pairs.mix(
                mm_gpu_target.combine(mm_human).map { sp, tdb, qdb -> tuple(sp, tdb, qdb, true) }
            )
        }
        // Not redundant: the CPU branch above is always constructed, so this is what drops
        // it again for a GPU-only run (--gpu_search true without --gpu_benchmark).
        mm_pairs = mm_pairs.filter { _sp, _t, _q, gpu -> search_modes.contains(gpu) }

        // The CPU spelling of both the variant label and the output filename is EXACTLY
        // what it was before the GPU arm existed, so a resume, a published region file and
        // an existing metrics row all still match. Only the GPU arm gets new names.
        //
        // The GPU variant is not called s<n>: --gpu 1 replaces the k-mer prefilter with the
        // ungapped one and -s stops having any effect, so a label saying s7 would name a
        // setting that did not apply. It names the prefilter that actually ran.
        def mm_variant = { gpu -> gpu ? "gpu_ungapped" : "s${params.mmseqs2_sensitivity}" }
        def mm_name    = { sp, v, gpu -> "${params.query_species}_vs_${sp}.${v}${gpu ? '.gpu' : ''}.tsv.gz" }

        mmseqs_in = mm_pairs.flatMap { species, tdb, qdb, gpu ->
            [
                tuple(species, "mmseqs2_seqseq", 1, gpu,
                      mm_variant(gpu), mm_name(species, "mmseqs2_seqseq", gpu), tdb, qdb),
                tuple(species, "mmseqs2_iterative", params.mmseqs2_iterations, gpu,
                      mm_variant(gpu), mm_name(species, "mmseqs2_iterative", gpu), tdb, qdb),
            ]
        }
        mmseqs_out = mmseqs2Search(mmseqs_in)
        // seqseq and iterative are separate tools downstream, so they are separate groups.
        countArm(SPECIES*.label, "mmseqs2_seqseq",    search_modes.size())
        countArm(SPECIES*.label, "mmseqs2_iterative", search_modes.size())

        // HHblits: build the human query profile DB once, every species target DB once.
        // is_query travels as an explicit flag rather than being inferred from the label.
        // The script used to test `label != "human"` to decide whether to build hhm+cs219,
        // which silently stops meaning anything once the human label carries a digest.
        hhblits_out = Channel.empty()
        if (!bench_only && !params.skip_hhblits) {
            // Filtered before hhblitsBuildDB, not after: the per-species profile database
            // is a third of this arm's cost, and building one for a target that never gets
            // searched is pure waste.
            def hhblits_labels = HHBLITS_SPECIES*.label
            all_for_hhdb = species_ch.filter { l, _f -> l in hhblits_labels }
                .map { l, f -> tuple(l, f, false) }
                .mix(Channel.of(tuple(HUMAN_LABEL, human_fasta, true)))
            hhdb_ch      = label_dbs(hhblitsBuildDB(all_for_hhdb), '_hhdb')
            human_hhdb   = hhdb_ch.filter { label, _db -> label == HUMAN_LABEL }.map { _label, db -> db }
            species_hhdb = hhdb_ch.filter { label, _db -> label != HUMAN_LABEL }

            hhblits_out = hhblitsSearch(species_hhdb.combine(human_hhdb))
            countArm(hhblits_labels, "hhblits", 1)
        }

        baseline_regions = phmmer_out.mix(jackhmmer_out).mix(mmseqs_out).mix(hhblits_out)

        // ---- ProstT5: 3Di predicted from sequence, no structures on either side ----
        // Deliberately OUTSIDE the structure guard below. This is the arm that can run
        // where AlphaFold coverage is too thin for Foldseek or Reseek, which is         // the regime the invertebrate claim lives in.
        if (!params.skip_prostt5 && !bench_only) {
            // Sherlock compute nodes have no outbound internet, so the download process
            // cannot work there -- its preflight fails in 30 seconds by design. When a
            // weights path is given it must exist; falling back to the download
            // would just re-fail with a message about the wrong thing.
            // With no --prostt5_weights, use the copy `make prostt5-weights` already put in
            // data/prostt5/weights, so a run does not have to name it. Download only when
            // that directory is missing or empty.
            def default_w = file("${projectDir}/data/prostt5/weights")
            def w = params.prostt5_weights ? file(params.prostt5_weights)
                  : (default_w.isDirectory() && default_w.list() ? default_w : null)
            if (params.prostt5_weights && !w.exists()) {
                error """
                |--prostt5_weights points at ${params.prostt5_weights}, which does not exist.
                |Compute nodes here have no outbound internet, so the pipeline cannot fetch it.
                |Download it once on a login node:
                |    make prostt5-weights
                |or pass --skip_prostt5 true to leave that arm out.
                """.stripMargin()
            }
            weights = w ? Channel.value(w) : prostt5Weights()

            // Human plus every target, each encoded exactly once. storeDir means a rerun
            // or a second species list reuses them rather than re-running the model.
            p5_dbs = prostt5Db(
                Channel.of(tuple(HUMAN_LABEL, human_fasta))
                    .mix(species_ch)
                    .combine(weights)
            )
            // storeDir forbids a tuple output, so the label comes back off the directory
            // name -- same trick kmerseekIndexAndSearch uses for its filenames.
            p5_labeled  = p5_dbs.map { d -> tuple(d.name - '_prostt5', d) }
            p5_human    = p5_labeled.filter { l, _d -> l == HUMAN_LABEL }.map { _l, d -> d }
            p5_targets  = p5_labeled.filter { l, _d -> l != HUMAN_LABEL }

            prostt5_out = prostt5Search(p5_targets.combine(p5_human))
            baseline_regions = baseline_regions.mix(prostt5_out.regions)
            countArm(SPECIES*.label, "prostt5", 1)
        }

        // ---- foldseek ----
        // Foldseek and Folddisco need actual structure files. An empty or missing
        // directory makes both fail deep inside a container with no usable message --
        // folddisco index exits 1 printing nothing at all -- so the emptiness is checked
        // here, where it can name the cause and the fix. `make sync-data` deliberately
        // does NOT ship structures (they are ~36 GB); `make sync-structures` does.
        // toRealPath() is load-bearing. Nextflow's file(...).list() does NOT follow a
        // symlink to a directory -- it returns the LINK'S OWN NAME, so a perfectly good
        // structures/mouse -> /somewhere/mouse listed as ["mouse"], matched nothing, and
        // this reported "no structures" for a directory full of them. Verified directly:
        // list() gives [mouse], toRealPath().list() gives the AF-*.cif files.
        def has_structs = { label ->
            def d = file("${params.structures}/${label}")
            if (!d.exists()) return false
            def real = file(d.toRealPath().toString())
            real.list().any { it ==~ /(?i)^AF-.*\.cif(\.gz)?$/ }
        }
        def struct_species = SPECIES.findAll { has_structs(it.label) }
        def missing_structs = SPECIES*.label - struct_species*.label
        def human_ok = has_structs('human')

        if (!params.skip_foldseek && (!human_ok || struct_species.isEmpty())) {
            log.warn """
            |Skipping the Foldseek and Folddisco arms: no AlphaFold structures found under
            |  ${params.structures}
            |  human structures present: ${human_ok}
            |  targets with structures : ${struct_species*.label ?: 'none'}
            |Both arms need query AND target structures. Populate them with
            |  make fetch-structures   (on the Mac, ~36 GB)
            |  make sync-structures    (Mac -> cluster)
            |or pass --skip_foldseek true to silence this. Every sequence-based arm runs
            |regardless; only the two structure arms are affected.
            """.stripMargin()
        }

        if (!params.skip_foldseek && human_ok && !struct_species.isEmpty()) {
            if (missing_structs) {
                log.warn "Structure arms skip ${missing_structs.join(', ')}: no .cif files staged for them"
            }
            def human_structs = file("${params.structures}/${params.query_species}")
            // Human plus every species with structures, each converted once per tool.
            struct_ch = Channel.fromList(
                struct_species.collect { s -> tuple(s.label, file("${params.structures}/${s.label}")) }
            ).mix(Channel.of(tuple(HUMAN_LABEL, human_structs)))

            fs_dbs    = label_dbs(foldseekDb(struct_ch), '_fsdb')
            fs_human  = fs_dbs.filter { l, _d -> l == HUMAN_LABEL }.map { _l, d -> d }
            fs_target = fs_dbs.filter { l, _d -> l != HUMAN_LABEL }

            // Targets only, and only when a GPU mode is requested -- see mmseqsPaddedDb.
            fs_gpu_target = search_modes.contains(true)
                ? label_dbs(foldseekPaddedDb(fs_target), '_fsdb_gpu')
                : Channel.empty()

            // CPU spelling unchanged, as for mmseqs above.
            def fs_variant = { gpu -> gpu ? "3di_aa_gpu" : "3di_aa" }
            def fs_name    = { sp, gpu -> "${params.query_species}_vs_${sp}.foldseek${gpu ? '.gpu' : ''}.tsv.gz" }

            fs_in = fs_target.combine(fs_human).map { sp, tdb, qdb ->
                tuple(sp, false, fs_variant(false), fs_name(sp, false), tdb, qdb)
            }
            if (search_modes.contains(true)) {
                fs_in = fs_in.mix(
                    fs_gpu_target.combine(fs_human).map { sp, tdb, qdb ->
                        tuple(sp, true, fs_variant(true), fs_name(sp, true), tdb, qdb)
                    }
                )
            }
            // Drops the always-constructed CPU branch for a GPU-only run -- see mmseqs above.
            fs_in = fs_in.filter { _sp, gpu, _v, _n, _t, _q -> search_modes.contains(gpu) }

            foldseek_out     = foldseekSearch(fs_in)
            baseline_regions = baseline_regions.mix(foldseek_out)
            countArm(struct_species*.label, "foldseek", search_modes.size())

            // ---- Reseek: same structures, opposite alphabet direction ----
            // No GPU path exists. The pinned reseek image links no CUDA library, its usage
            // text names no device flag and the binary contains no CUDA symbols, so there is
            // nothing to enable and --gpu_benchmark leaves it out rather than timing a
            // CPU-only tool twice.
            if (!params.skip_reseek && !bench_only) {
                // Human goes through the same cached conversion as the targets; it used to
                // re-parse the whole human structure directory on every search.
                // Only the TARGET side needs a Mu fasta: -dbmu prefilters the database,
                // and the query is read straight from its .bca. Human's mu is built anyway
                // (one process, one output shape) and simply dropped here.
                rs_db     = reseekConvert(struct_ch)
                rs_human  = rs_db.filter { l, _b, _m -> l == HUMAN_LABEL }.map { _l, b, _m -> b }
                rs_target = rs_db.filter { l, _b, _m -> l != HUMAN_LABEL }

                reseek_out = reseekSearch(rs_target.combine(rs_human))
                baseline_regions = baseline_regions.mix(reseek_out)
                countArm(struct_species*.label, "reseek", 1)
            }

            // ---- folddisco ----
            // Also CPU-only: no GPU flag on `folddisco query`, no CUDA symbols in the
            // binary, no CUDA library linked. Left out of --gpu_benchmark for the same
            // reason as reseek.
            if (!params.skip_folddisco && !bench_only) {
                fd_index = folddiscoIndex(
                    Channel.fromList(
                        struct_species.collect { s -> tuple(s.label, file("${params.structures}/${s.label}")) }
                    )
                )
                fd_chunks = Channel.of(0..(params.folddisco_chunks - 1)).flatten()
                // The structures ride along to the query. It never names them, but staging
                // them is what binds ${params.structures}/<species> into the container, and
                // that is where the index recorded its structures and where `folddisco
                // query` reopens them. Re-derived from the emitted label rather than joined
                // against a second channel, so there is only one expression in the file
                // that says where a species' structures live.
                fd_out = folddiscoQuery(
                    fd_index.map { sp, idx -> tuple(sp, idx, file("${params.structures}/${sp}")) }
                            .combine(Channel.of(human_structs))
                            .combine(fd_chunks)
                )
                folddisco_regions = folddiscoMerge(fd_out.groupTuple(by: 0))
                baseline_regions  = baseline_regions.mix(folddisco_regions)
                countArm(struct_species*.label, "folddisco", 1)
            }
        }
    }

    // ---- score every arm ----
    all_regions = kmerseek_regions.mix(baseline_regions)

    // join on species to attach that species' domain-transfer map, plus the shared truth
    // Divergence axis for this benchmark. The 200-series used human-mouse percent identity
    // because it had one target species; here the species IS the divergence axis, so its
    // age travels with every metric row and notebooks can plot against it directly.
    def MYA = SPECIES.collectEntries { [(it.label): params.cross_species ? null : it.mya] }

    // Every truth set for one species, gathered into ONE bundle rather than crossed into
    // the region channel. Still joined on (truth_set, species), so a run still never scores
    // Pfam regions against a Swiss-Prot map -- the pairing now travels as three parallel
    // lists in index order instead of as three separate tasks.
    //
    // Why this shape. Crossing here made each arm's region file an input to THREE tasks,
    // one per truth set, and a region file is the only large thing scoring reads. Measured
    // on the 2026-09-01 midi-plus trace: scoreDomainCalls read 1_113.8 GB of read_bytes
    // over 756 tasks while its rchar was 20.4 GB, so essentially every byte arrives as an
    // mmap fault rather than a read() -- and the per-task floor is 80 MB, which caps
    // everything shared (truth, domain map, covariates, identity, disorder) at under 6% of
    // the total. What scales is the arm's own regions: 99 MB per arm-scoring on average,
    // and 405 MB for mouse/gbmr7 against 16 MB for mouse/protein20 at the same arm count.
    // Reading it once for all three truth sets is the only multiplier this file controls.
    //
    // groupTuple keeps the three lists in the same order because they are grouped out of
    // the same tuples, and the script pairs them by index off the STAGED paths.
    //
    // The cost of bundling is that no arm is scored until EVERY truth arm exists, where
    // before each truth set's scoring started as soon as its own map did. That is free in
    // practice: buildSwissprotTruth is the slowest of them at a few minutes and it runs
    // alongside the searches, which are hours.
    truth_bundle = map_ch
        .combine(truth_sets, by: 0)
        .map { ts, sp, domain_map, truth -> tuple(sp, ts, truth, domain_map) }
        .groupTuple(by: 0)

    score_in = all_regions
        .map { species, tool, variant, regions ->
            tuple(species, tool, variant, MYA[species], regions)
        }
        .combine(covariates)
        // Identity is per (species, domain instance), so it joins on species. An empty
        // sentinel keeps the process signature fixed when --skip_identity is set.
        .combine(
            params.skip_identity
                ? Channel.fromList(SPECIES.collect { tuple(it.label, file("${projectDir}/assets/NO_IDENTITY")) })
                : identity_ch,
            by: 0
        )

    // One task per (species, scoring group) -- see params.score_group_by for what a group
    // is and why it is no longer the whole species. Every truth set is scored inside that
    // one task, which is what stops the same region file being faulted in three times.
    //
    // The per-arm shape was ~10_100 SLURM jobs for a full sweep, each a few seconds of work
    // behind minutes of scheduler latency, and Sherlock rate-limits submission per hour --
    // a run died with "Reached jobs per hour limit" partway through. Grouping by species
    // alone took that to 27 and went too far the other way: ecoli put 415 arms of every
    // tool in one job, sized for the largest file among them, and an OOM on arm 12 threw
    // away the other 818. The default now splits by tool, and kmerseek again by alphabet.
    //
    // covariates, identity and disorder are identical within a group, so .first() on each
    // is exact rather than an approximation; only tools, variants and regions vary. The
    // truth sets are attached AFTER the grouping, per species, for the same reason.
    // Each species' own proteome disorder, keyed by the filename proteomeDisorder writes.
    // Falls back to the sentinel per species rather than globally, so a species whose
    // prediction is missing loses only its own target-side axis.
    tdis_by_species = params.skip_metapredict
        ? Channel.empty()
        : disorder_all.map { f -> tuple(f.name.replaceAll(/\.disorder_metapredict\.parquet$/, ''), f) }

    score_in = score_in
        .combine(
            params.skip_metapredict
                ? Channel.fromList(SPECIES.collect {
                      tuple(it.label, file("${projectDir}/assets/NO_DISORDER")) })
                : tdis_by_species,
            by: 0
        )

    // The two region-level covariate tables. One file each, not per species -- they are
    // properties of the human query domains -- so these broadcast rather than join. A run
    // without structures or with --skip_metapredict has no table to stage, and the sentinel
    // keeps the process signature fixed the way every other optional input here does.
    score_in = score_in
        .combine(cov_out.region_plddt
                     .ifEmpty(file("${projectDir}/assets/NO_REGION_PLDDT")))
        .combine(region_disorder
                     .ifEmpty(file("${projectDir}/assets/NO_REGION_DISORDER")))

    if (!(params.score_group_by in ['species', 'tool', 'alphabet'])) {
        error "--score_group_by takes species, tool or alphabet; got " +
              "'${params.score_group_by}'."
    }

    score_grouped = score_in
        .map { sp, tool, variant, mya, regions, cov, ident, tdis, rpl, rdis ->
            // groupKey carries the expected size WITH the key, so each group is released
            // the moment its own arms are all in rather than when the whole channel
            // closes. Without it, no scoring could start until the last kmerseek search of
            // the last species finished.
            def grp = scoreGroup(tool, variant)
            if (grp == null) {
                error "cannot read an alphabet out of the kmerseek variant `${variant}`, " +
                      "so it cannot be assigned a scoring group. Expected " +
                      "<alphabet>_k<ksize>_lc<True|False>. Run with " +
                      "--score_group_by tool to group kmerseek as one instead."
            }
            tuple(groupKey(tuple(sp, grp), arms_per_group[[sp, grp]]),
                  tool, variant, mya, regions, cov, ident, tdis, rpl, rdis)
        }
        // remainder: true is the safety net for the count being WRONG. If arms_per_group
        // over-counts, the group never reaches its size and would hang forever; with
        // remainder it is released at channel close instead, which is exactly the
        // behaviour this change replaces. An under-count still emits early, which is why
        // the count is accumulated beside the arms rather than restated. A kmerseekSearch
        // that retryOnKillElseIgnore ignored is now one way a group comes up short: the
        // ignored task emits nothing, the group is counted for it anyway, and remainder
        // releases the group with that arm missing once the channel closes.
        .groupTuple(by: 0, remainder: true)
        .map { key, tools, variants, myas, regions, covs, idents, tdiss, rpls, rdiss ->
            // Same .first() as the other three: these are one file for the whole run, so
            // every arm in a group carries the identical path.
            tuple(key[0], key[1], tools, variants, myas.first(), regions,
                  covs.first(), idents.first(), tdiss.first(),
                  rpls.first(), rdiss.first())
        }
        // Truth sets ride in AFTER the grouping, so the arms are grouped once and every
        // truth set reads the same staged region files.
        .combine(truth_bundle, by: 0)
        .map { sp, grp, tools, variants, mya, regions, cov, ident, tdis, rpl, rdis,
               ts_labels, truths, maps ->
            tuple(sp, grp, tools, variants, mya, regions,
                  ts_labels, truths, maps, cov, ident, tdis, rpl, rdis)
        }

    // Read back off the same map the groups are keyed by, so the line cannot describe a
    // grouping the run is not using.
    def groups_per_species = arms_per_group.keySet().countBy { it[0] }
    def arms_per_species   = [:].withDefault { 0 }
    arms_per_group.each { k, v -> arms_per_species[k[0]] += v }
    log.info "  scoring : grouped by ${params.score_group_by} -- " +
             arms_per_species.sort().collect { sp, n ->
                 "${sp}: ${n} arms in ${groups_per_species[sp]} tasks"
             }.join(', ')

    scored = scoreDomainCalls(score_grouped)

    // ---- hmmscan annotation ceiling ----
    ceiling_metrics = Channel.empty()
    ceiling_curves  = Channel.empty()
    // The annotation ceiling is a property of Pfam-A, not of any search arm, so a GPU/CPU
    // timing run has no use for it and would pay for a whole-proteome hmmscan to learn
    // nothing new.
    // Say when the arm is off and why. run_hmmscan defaults to file(pfam_hmm).exists(), so
    // on a machine where Pfam-A.hmm was never staged it silently evaluates to false and the
    // ceiling just never appears -- which is exactly what happened on the cluster for every
    // run of this pipeline, unnoticed, because nothing ever said so. A default computed
    // from a filesystem check has to announce itself when it turns something off.
    if (!params.run_hmmscan && !params.gpu_benchmark) {
        log.warn "hmmscan annotation ceiling DISABLED: no HMM at ${params.pfam_hmm}. " +
                 "That ceiling is what makes the Pfam numbers interpretable -- Pfam truth " +
                 "IS hmmscan output, so it measures the most any tool could score and " +
                 "quantifies the circularity. Stage it with `make sync-pfam`, or pass " +
                 "--pfam_hmm, or --run_hmmscan false to silence this."
    }
    if (params.run_hmmscan && !params.gpu_benchmark) {
        def pfam_hmm = file(params.pfam_hmm)
        // hmmpress writes Pfam-A.hmm.{h3m,h3i,h3f,h3p} alongside the .hmm; hmmscan needs them.
        def pfam_aux = file("${params.pfam_hmm}.h3*")
        // Checked rather than assumed: the .hmm existing is what switches this arm on, but
        // hmmscan reads the PRESSED files. With the .hmm alone the arm turns on and then
        // dies inside the container, hours later, on a database it cannot read.
        if (pfam_aux.isEmpty()) {
            error "found ${params.pfam_hmm} but none of its .h3m/.h3i/.h3f/.h3p press " +
                  "files. hmmscan reads those, not the .hmm text. Run `hmmpress " +
                  "${params.pfam_hmm}` where the file lives, then re-sync, or pass " +
                  "--run_hmmscan false."
        }
        hmmscan_out = hmmscanAnnotate(Channel.of(tuple(human_fasta, pfam_hmm, pfam_aux)))
        // The ceiling is scored against Pfam only: hmmscan IS the Pfam annotation
        // procedure, so a Swiss-Prot row for it would compare two unrelated label spaces.
        ceiling     = scoreHmmscanCeiling(
            hmmscan_out.combine(truth_out.truth).combine(covariates)
        )
        ceiling_metrics = ceiling.metrics
        ceiling_curves  = ceiling.curve
    }

    agg = aggregateMetrics(
        scored.metrics.mix(ceiling_metrics).collect(),
        scored.curve.mix(ceiling_curves).collect(),
    )

    // The boundary diagnostic, when a tokenizer was named. It reads only the query FASTA
    // and the Pfam annotations, so it does not wait on a single search -- but its output
    // has to reach the report, which is why it is a channel rather than a hand-run script
    // whose JSON someone remembers to copy into the outdir.
    bpe_ch = params.bpe_tokenizer
        ? hpBpeBoundary(Channel.of(tuple(file(params.bpe_tokenizer), human_fasta, annotations)))
        : Channel.value(file("${projectDir}/assets/NO_BPE"))

    if (!params.skip_multiqc) {
        // ifEmpty([]) rather than a bare collect(): collect() on an empty channel emits
        // nothing at all, which would leave buildMultiqcInputs with an input channel that
        // never fires and drop the whole report on any run without kmerseek timings.
        multiqcFromMetrics(agg.metrics, agg.curves, human_fasta,
                           kmerseek_timings.collect().ifEmpty([]), bpe_ch,
                           kmerseek_spectra.collect().ifEmpty([]))
    }
}


// ---------------------------------------------------------------------------
// `nextflow run main.nf -entry randomAlphabets --extra_encoded_alphabets <manifest>`
//
// kmerseek index and search for 2-letter partitions that are not kmerseek alphabets
// (notebook 246). Searches only: the region tables go to ${outdir}/kmerseek under the same
// names the main workflow uses, and are scored outside the pipeline
// (scripts/reduce_swissprot_instance_landing.py), the same way notebook 244 scored the
// real arms. The same two processes as the main sweep, so memory, retries and storeDir
// behave the same; a partition's label sizes its memory as a 2-class alphabet (see
// alphabetClasses).
// ---------------------------------------------------------------------------
workflow randomAlphabets {
    if (!params.extra_encoded_alphabets) {
        error "-entry randomAlphabets needs --extra_encoded_alphabets <manifest.tsv>"
    }
    def ARMS = params.extra_encoded_alphabets.toString().tokenize(',').collectMany { mpath ->
      def manifest = file(mpath.trim())
      if (!manifest.exists()) error "no manifest at ${manifest}"
      def lines  = manifest.readLines().findAll { it.trim() && !it.startsWith('#') }
      def header = lines[0].split('\t') as List
      ['name', 'partition_tsv'].each { col ->
          if (!(col in header)) error "${manifest}: no '${col}' column in ${header}"
      }
      lines.drop(1).collect { line ->
        def row = [header, line.split('\t') as List].transpose().collectEntries()
        def part = row.partition_tsv == '-' ? null : manifest.parent.resolve(row.partition_tsv)
        if (part && !part.exists()) error "${manifest}: partition file ${part} does not exist"
        if (row.name.startsWith('hp_') && part) {
            error "${row.name}: an encoded partition may not be named hp_*, which names kmerseek's own alphabets"
        }
        [name: row.name, partition: part, alphabet: row.alphabet ?: 'protein20']
      }
    }
    def dupNames = ARMS*.name.countBy { it }.findAll { _n, c -> c > 1 }*.key
    if (dupNames) error "arm names repeated across the manifests: ${dupNames.join(', ')}"
    def PENALTIES = extendPenalties()
    def ksizes = params.extra_encoded_ksizes.toString().tokenize(',').collect { it.trim() as int }

    def human_fasta = file("${params.qfo_dir}/Eukaryota/UP000005640_9606.fasta")
    def human_label = "human-" + java.security.MessageDigest.getInstance('MD5')
        .digest(human_fasta.bytes).encodeHex().toString().take(8)
    def targets = SPECIES.collect { s ->
        tuple(s.label, file("${params.qfo_dir}/${s.subdir}/${s.proteome}_${s.taxon}.fasta"))
    }
    log.info """
    |  randomAlphabets
    |  arms    : ${ARMS*.name.join(', ')}
    |  ksizes  : ${ksizes.join(', ')}, low-complexity mask off
    |  extend  : C = ${PENALTIES.join(', ')}, X-drop ${PENALTIES.collect { extraEncodedXdrop(it) }.join(', ')}, chain gap ${params.extra_encoded_chain_max_gap} / shift ${params.extra_encoded_chain_max_shift}
    |  image   : ${params.kmerseek_image}
    |  query   : ${human_fasta} (${human_label})
    |  targets : ${targets*.get(0).join(', ')}
    |  indexes : ${ARMS.size()} x ${ksizes.size()} x ${targets.size()} = ${ARMS.size() * ksizes.size() * targets.size()}
    |  searches: x ${PENALTIES.size()} penalties = ${ARMS.size() * ksizes.size() * targets.size() * PENALTIES.size()}
    """.stripMargin()

    // Every proteome, human included, under every partition that has one. An arm with no
    // partition (the built-in alphabet in the laptop control manifest) uses the FASTA as is.
    def encoded_arms = ARMS.findAll { it.partition }
    def proteomes = [tuple(human_label, human_fasta)] + targets
    enc_in = Channel.fromList(proteomes.collectMany { lab, fa ->
        encoded_arms.collect { a -> tuple(lab, fa, a.name, a.partition) }
    })
    encoded = encodeFastaPartition(enc_in).map { f ->
        def m = (f.name =~ /^(.+?)\.(.+)\.fasta$/)
        tuple(m[0][1], m[0][2], f)
    }
    plain = Channel.fromList(proteomes.collectMany { lab, fa ->
        ARMS.findAll { !it.partition }.collect { a -> tuple(lab, a.name, fa) }
    })
    // (proteome label, arm name, fasta) for every proteome under every arm
    fastas = encoded.mix(plain)

    def alphabetOf = ARMS.collectEntries { [it.name, it.alphabet] }
    index_in = fastas
        .filter { lab, _name, _f -> lab != human_label }
        .combine(Channel.fromList(ksizes))
        .map { sp, name, f, k -> tuple(sp, f, alphabetOf[name], name, k) }
    idx_out = kmerseekExtendIndex(index_in)

    target_bytes = index_in.map { sp, f, _cli, name, k -> tuple("${sp}|${name}|${k}".toString(), f.size()) }
    query_for = fastas.filter { lab, _n, _f -> lab == human_label }.map { _l, name, f -> tuple(name, f) }
    search_in = idx_out
        .map { d ->
            def m = (d.name =~ /^(.+?)\.(.+)\.k(\d+)\.lcfalse\.kmerseek\.rocksdb$/)
            if (!m) error "cannot parse kmerseek index directory name: ${d.name}"
            tuple("${m[0][1]}|${m[0][2]}|${m[0][3]}".toString(), m[0][1], m[0][2], m[0][3] as int, d)
        }
        .join(target_bytes)
        .map { _key, sp, name, k, d, bytes -> tuple(name, sp, k, d, bytes) }
        .combine(query_for, by: 0)
        .combine(Channel.fromList(PENALTIES))
        .map { name, sp, k, d, bytes, q, c ->
            tuple(sp, alphabetOf[name], name, k, c, bytes, d, q)
        }
    kmerseekExtendSearch(search_in)
}


// ---------------------------------------------------------------------------
// One HTML report. Shared by the main workflow and the `report` entry, so a rebuild from
// published results goes through exactly the code path the pipeline itself used.
// ---------------------------------------------------------------------------
workflow multiqcFromMetrics {
    take:
    metrics
    curves
    human_fasta
    kmerseek_timings
    bpe_boundary
    kmerseek_spectra

    main:
    mqc_in = metrics
        .combine(curves)
        .combine(bpe_boundary)
        // resolveTrace() runs when this fires, which is after aggregateMetrics finished.
        .map { m, c, b -> tuple(m, c, resolveTrace(), file(human_fasta), b) }

    flow_module = Channel.value(file("${projectDir}/../shared/flow_diagram.py"))
    explainers  = Channel.value(file("${projectDir}/../shared/metric_explainers.py"))
    sections = buildMultiqcInputs(mqc_in, flow_module, explainers, kmerseek_timings, kmerseek_spectra).sections
    multiqcReport(sections.combine(Channel.of(file(params.multiqc_config))))
}


// ---------------------------------------------------------------------------
// `nextflow run main.nf -entry report` — rebuild the report from an outdir that already
// holds aggregated metrics, without re-running a single search.
//
// This is the normal way to get the report after a long sweep: the trace is only complete
// once the run has ended, and rerunning the whole pipeline to pick it up would be absurd.
// Point --trace_file at the run whose resource numbers you want.
//
// With --report_outdirs it instead re-aggregates the per-arm parquets of several runs into
// one report -- see the note on that param for why the alternatives do not work.
// ---------------------------------------------------------------------------
workflow report {
    def outdir  = file(params.outdir)
    def metrics = file("${outdir}/all_domain_metrics.parquet")
    def curves  = file("${outdir}/all_domain_curves.parquet")

    def source_dirs = params.report_outdirs
        ? params.report_outdirs.tokenize(',').collect { file(it.trim()) }
        : null

    if (!source_dirs && !metrics.exists()) {
        error """
        |No aggregated metrics at ${metrics}.
        |The report is built from what aggregateMetrics published, so the pipeline has to
        |have run first. Point --outdir at the run you want reported on.
        |
        |To combine several runs that each scored a different set of arms, name their
        |output directories instead:
        |    --report_outdirs <outdir A>,<outdir B> --outdir <where the combined one goes>
        """.stripMargin()
    }
    if (!source_dirs && !curves.exists()) {
        log.warn "No ${curves} -- the PR and ROC sections will be skipped."
    }

    // Without --report_trace this run writes its own trace, and anything found in the
    // launch directory is that empty file rather than the run being reported on. Passing
    // the flag is what turns this run's trace observer off, so it is required rather than
    // inferred -- there is no way to read a trace the observer is also writing.
    //
    // An error, not a warning: a warning would be read after the resource sections had
    // already come out blank.
    if (!params.report_trace) {
        error """
        |No --report_trace given.
        |
        |The report's time, CPU and memory sections come from the trace of the run being
        |reported on, and Nextflow truncates any trace file it is itself writing. Naming
        |the earlier run's trace with --report_trace is what switches this run's trace
        |observer off, so it has to be explicit:
        |
        |    nextflow run main.nf -entry report -profile <profile> \\
        |        --outdir <outdir> --report_trace run/qfo_pfam_region.<date>.trace.txt
        |
        |or just `make multiqc`, which fills it in from the newest trace under run/.
        |To build the accuracy sections alone, pass --report_trace none.
        """.stripMargin()
    }
    def trace = resolveTrace()

    def human_fasta = file("${params.qfo_dir}/Eukaryota/UP000005640_9606.fasta")

    // kmerseek's timings come off disk here, not off a channel, because no kmerseek
    // process runs in this entry. They sit in the search storeDir next to the regions
    // parquet they describe, which is the whole reason they survive a run that executed
    // nothing: `-entry report` reads exactly the files a store hit would have served.
    //
    // Per SOURCE outdir, not per run: kmerseekSearch's storeDir is "${params.outdir}/kmerseek",
    // so two runs with different outdirs each hold only their own arm's records.
    def timing_dirs = source_dirs ?: [outdir]
    def ks_timings = timing_dirs.collectMany { d ->
        file("${d}/kmerseek").exists() ? file("${d}/kmerseek/*.timings.jsonl") : []
    }

    // The spectra come off disk here for the same reason the timings do: no kmerseek
    // process runs in this entry, and kmerseekIndex published them to <outdir>/spectra
    // during the sweep. Read per SOURCE outdir, so a report combining two runs gets both
    // sets. Absent is normal -- a run that skipped kmerseek, or one whose store predates
    // the spectrum output -- and the section is simply not drawn.
    def ks_spectra = timing_dirs.collectMany { d ->
        file("${d}/spectra").exists() ? file("${d}/spectra/*.csv.gz") : []
    }

    def metrics_ch
    def curves_ch

    if (source_dirs) {
        // --outdir is where the COMBINED aggregate is published, so it cannot also be one
        // of the sources: aggregateMetrics writes all_domain_metrics.parquet into it, and
        // that would replace a source run's own aggregate with the union. The union is a
        // superset, which is exactly what makes it hard to notice -- the file still looks
        // right, and only the arm counts say it now describes a different run.
        def outdir_abs = outdir.toAbsolutePath().normalize().toString()
        def clashing = source_dirs.findAll {
            it.toAbsolutePath().normalize().toString() == outdir_abs
        }
        if (clashing) {
            error """
            |--outdir ${outdir} is also listed in --report_outdirs.
            |The combined aggregate is published into --outdir, so pointing it at a source
            |run would overwrite that run's own all_domain_metrics.parquet with the union.
            |Give the combined report a directory of its own.
            """.stripMargin()
        }

        def missing = source_dirs.findAll { !it.exists() }
        if (missing) {
            error "--report_outdirs names directories that do not exist: ${missing.join(', ')}"
        }

        // The per-arm parquets, not the aggregates. scoreDomainCalls publishes one of each
        // per (tool, variant, species); concatenating them is all aggregateMetrics does.
        def metric_files = source_dirs.collectMany { file("${it}/metrics/*.metrics.parquet") }
        def curve_files  = source_dirs.collectMany { file("${it}/curves/*.curve.parquet") }

        if (!metric_files) {
            error """
            |No per-arm metrics under any of --report_outdirs.
            |Looked for <outdir>/metrics/*.metrics.parquet in:
            |  ${source_dirs.join('\n  ')}
            |Those are published by scoreDomainCalls during a run, so a run that never got
            |as far as scoring leaves the directory empty.
            """.stripMargin()
        }

        // Two sources holding the same arm would be staged into one directory, where
        // Nextflow renames the second to avoid the collision and the concatenation
        // silently counts that arm twice. Erroring rather than de-duplicating, for the
        // same reason the combo check upstream errors: a repeated arm is usually the
        // symptom of naming the wrong pair of directories, and quietly dropping one would
        // hide that while also making the choice of which copy wins invisible.
        def dupArms = metric_files*.name.countBy { it }.findAll { _n, c -> c > 1 }*.key
        if (dupArms) {
            error """
            |The same arm appears in more than one of --report_outdirs:
            |  ${dupArms.take(10).join('\n  ')}${dupArms.size() > 10 ? "\n  ... and ${dupArms.size() - 10} more" : ''}
            |Combining them would count those arms twice. The runs being combined are meant
            |to cover DIFFERENT arms -- a kmerseek-only run against a run that did the
            |baselines, say -- so an overlap means one of the directories is not the one
            |you meant.
            """.stripMargin()
        }

        log.info "combining ${metric_files.size()} scored arms and ${curve_files.size()} " +
                 "curves from ${source_dirs.size()} outdirs into ${outdir}, trace ${trace}, " +
                 "${ks_timings.size()} kmerseek timing records, " +
                 "${ks_spectra.size()} spectra"

        // Channel.value, not Channel.of: one task staging every file, which is what
        // `path 'metrics/*'` expects and what the main workflow's .collect() produces.
        def agg = aggregateMetrics(Channel.value(metric_files), Channel.value(curve_files))
        metrics_ch = agg.metrics
        curves_ch  = agg.curves
    }
    else {
        log.info "building the report from ${outdir}, trace ${trace}, " +
                 "${ks_timings.size()} kmerseek timing records, " +
                 "${ks_spectra.size()} spectra"
        metrics_ch = Channel.of(metrics)
        curves_ch  = Channel.of(curves.exists() ? curves : file("${projectDir}/assets/NO_CURVES"))
    }

    // Read off disk, exactly like the kmerseek timings above and for the same reason: the
    // diagnostic is run once by hand and published, so a report rebuild picks up whatever
    // the last run left there without re-running anything.
    def bpe = file("${outdir}/diagnostics/hp_bpe_boundary.json")

    multiqcFromMetrics(
        metrics_ch,
        curves_ch,
        human_fasta,
        Channel.of(ks_timings),
        Channel.of(bpe.exists() ? bpe : file("${projectDir}/assets/NO_BPE")),
        Channel.of(ks_spectra),
    )
}

// =========================================================================================
// No-search baselines: what a reader scores with no database at all.
//
// Run as its own entry after a finished run, on that run's query set and truth tables
// (`make run-no-search-baselines` writes the command):
//
//   nextflow run main.nf -entry noSearchBaselines -profile sherlock \
//       --baseline_run_dir ../data/midi-plus/results --outdir ../data/midi-plus/results ...
//
// It reads, and never rewrites, the finished run's truth/ and truth_swissprot/ folders and
// the Pfam-N truth, so the baselines are scored against exactly the tables every search
// tool in that run was scored against. Everything it writes goes under
// ${params.outdir}/no_search. bin/no_search_baselines.py says what each baseline is;
// assets/no_search_baselines.tsv says which truth set and feature type each can address.
//
// Every task is small. On the midi-plus queries the closest measured tasks are
// proteomeDisorder (metapredict on the same 998 queries, job 41567300: 12.3 s, 3.3 GB
// peak), buildSwissprotTruth (reads the whole Swiss-Prot flat file, job 42866517: 47.7 s,
// 654.5 MB peak) and scoreHmmscanCeiling (direct scoring on the Pfam truth, job 42867710:
// 4.6 s, 109.8 MB peak), all in run-midi-plus/qfo_pfam_region.2026-09-*.trace.txt.
// =========================================================================================

params.baseline_run_dir              = null
params.baseline_reference_fasta      = null   // whole human proteome, for the frequency bins
params.baseline_reference_annotation = null   // whole-proteome human_pfam_domains.parquet
// IUPred is under an academic licence that forbids passing it on, so it is never put in an
// image or in git. `make stage-iupred` copies iupred_string.c and its two data files
// (histo, ss) from InterProScan's bin/mobidb/idrpred/bin/IUPred/src.zip into a folder on
// Sherlock, and iupredLong compiles it there, as notebook 341 compiled the same file.
params.iupred_dir                    = null
// IUPred long (Dosztanyi et al. 2005) and metapredict v3 both read a score above 0.5 as
// disordered.
params.disorder_cutoff               = 0.5
// Images used only here, so they are params rather than `container '...'` literals: the
// Makefile's ALL_CONTAINERS collects every literal, and every main-run launch would then
// pull and convert these two as well (gcc alone is about 1.4 GB).
// gcc 14.2.0, by digest; a Debian userland, so bash, awk and ps are present.
params.gcc_image   = 'docker.io/library/gcc@sha256:b99b86a28812b1e6453a231a947dc43d76fe192788a12f344a9b568bf9f5d24c'
// BLAST+ 2.16.0 (build h66d330f_5). Its segmasker is NCBI's copy of SEG (Wootton and
// Federhen 1993); `segmasker -version` printed "segmasker: 1.0.0, blast 2.16.0" from this
// image on 2026-10-16.
params.blast_image = 'quay.io/biocontainers/blast@sha256:9dfc69f990c0aeb936276ee591ed32919a79f46dfa34060055e05a050a17959c'
params.disorder_min_length           = 20

// <tool>.<variant> names of every call file, in one place so script and stub agree with
// assets/no_search_baselines.tsv.
def baselineVariants = { tool ->
    def tag = "t${params.disorder_cutoff}_min${params.disorder_min_length}"
    [
        iupred:      ["long_${tag}_disordered", "long_${tag}_compbias", "long_${tag}_region"],
        metapredict: ["v3_${tag}_disordered", "v3_${tag}_compbias", "v3_${tag}_region"],
        seg:         ["segmasker_default_compbias", "segmasker_default_repeat"],
    ][tool]
}

process kdScan {
    tag "kyte_doolittle"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/calls_raw", mode: 'copy'

    input:
    path query_fasta

    output:
    path "kyte_doolittle.*.tsv", emit: calls

    script:
    """
    no_search_baselines.py kd --fasta ${query_fasta} \\
        --label TRANSMEM --out kyte_doolittle.w19_t1.6_transmem.tsv \\
        --label INTRAMEM --out kyte_doolittle.w19_t1.6_intramem.tsv
    """

    stub:
    """
    printf 'sp|P1|A_HUMAN\\tTRANSMEM\\t10\\t30\\t2.0\\tNA\\n' > kyte_doolittle.w19_t1.6_transmem.tsv
    printf 'sp|P1|A_HUMAN\\tINTRAMEM\\t10\\t30\\t2.0\\tNA\\n' > kyte_doolittle.w19_t1.6_intramem.tsv
    """
}

process iupredLong {
    tag "iupred long"
    label 'no_search'
    container params.gcc_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/residue_scores", mode: 'copy'

    input:
    tuple path(query_fasta), path(iupred_dir)

    output:
    path "iupred_long.residue_scores.tsv", emit: scores

    script:
    """
    gcc -O2 -o iupred_string ${iupred_dir}/iupred_string.c -lm
    export IUPred_PATH=\$(readlink -f ${iupred_dir})
    # One line per protein: accession <tab> sequence. Accession as
    # no_search_baselines.accession_of: the second |-field of a UniProt name.
    awk '/^>/ { if (s != "") print n "\\t" s
                split(substr(\$1, 2), f, "|"); n = (f[2] != "" ? f[2] : substr(\$1, 2))
                s = ""; next }
         { s = s \$0 }
         END { if (s != "") print n "\\t" s }' ${query_fasta} > seqs.tsv
    : > iupred_long.residue_scores.tsv
    while IFS=\$'\\t' read -r acc seq; do
        ./iupred_string "\$seq" long \\
          | awk -v a="\$acc" '\$1 ~ /^[0-9]+\$/ && NF == 3 { print a "\\t" \$1 "\\t" \$3 }' \\
          >> iupred_long.residue_scores.tsv
    done < seqs.tsv
    # Every residue scored, or fail here rather than as missing calls later.
    want=\$(awk -F'\\t' '{ n += length(\$2) } END { print n }' seqs.tsv)
    got=\$(wc -l < iupred_long.residue_scores.tsv)
    [ "\$want" -eq "\$got" ] || { echo "IUPred scored \$got of \$want residues" >&2; exit 1; }
    """

    stub:
    """
    printf 'P1\\t1\\t0.9\\n' > iupred_long.residue_scores.tsv
    """
}

process metapredictScores {
    tag "metapredict"
    label 'no_search'
    container params.metapredict_image
    cpus 1
    // 3.3 GB peak for the same model on the same 998 queries (proteomeDisorder, job
    // 41567300), so 8 GB rather than 4 on the first attempt.
    memory { 8.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/residue_scores", mode: 'copy'

    input:
    path query_fasta

    output:
    path "metapredict.residue_scores.tsv", emit: scores

    script:
    """
    metapredict_residue_scores.py --fasta ${query_fasta} --out metapredict.residue_scores.tsv
    """

    stub:
    """
    printf 'P1\\t1\\t0.9\\n' > metapredict.residue_scores.tsv
    """
}

process segmasker {
    tag "seg"
    label 'no_search'
    container params.blast_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/residue_scores", mode: 'copy'

    input:
    path query_fasta

    output:
    path "seg.intervals.txt", emit: intervals

    script:
    // No -window, -locut or -hicut: segmasker's defaults (12, 2.2, 2.5) are SEG's own.
    """
    segmasker -version
    segmasker -in ${query_fasta} -infmt fasta -outfmt interval -out seg.intervals.txt
    """

    stub:
    """
    printf '>sp|P1|A_HUMAN\\n0 - 11\\n' > seg.intervals.txt
    """
}

process baselineCalls {
    // The per-residue outputs above become calls here, through one run-finding function.
    tag "${tool}"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/calls_raw", mode: 'copy'

    input:
    tuple val(tool), path(raw)

    output:
    path "${tool}.*.tsv", emit: calls

    script:
    def v = baselineVariants(tool)
    if (tool == 'seg')
        """
        no_search_baselines.py seg --intervals ${raw} \\
            --label COMPBIAS --out seg.${v[0]}.tsv \\
            --label REPEAT   --out seg.${v[1]}.tsv
        """
    else
        """
        no_search_baselines.py runs --scores ${raw} \\
            --cutoff ${params.disorder_cutoff} --min-length ${params.disorder_min_length} \\
            --label REGION_DISORDERED --out ${tool}.${v[0]}.tsv \\
            --label COMPBIAS          --out ${tool}.${v[1]}.tsv \\
            --label REGION            --out ${tool}.${v[2]}.tsv
        """

    stub:
    def v = baselineVariants(tool)
    """
    printf 'P1\\tCOMPBIAS\\t1\\t20\\t1.0\\tNA\\n' > ${tool}.${v[0]}.tsv
    printf 'P1\\tCOMPBIAS\\t1\\t20\\t1.0\\tNA\\n' > ${tool}.${v[1]}.tsv
    if [ "${v.size()}" -gt 2 ]; then
        printf 'P1\\tREGION\\t1\\t20\\t1.0\\tNA\\n' > ${tool}.${v[2]}.tsv
    fi
    """
}

process familyFrequency {
    tag "pfam_family_frequency"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/calls_raw", mode: 'copy'

    input:
    // The query FASTA and the reference proteome can share a file name (both are
    // UP000005640_9606.fasta for human), so each is staged in its own folder.
    tuple path(query_fasta, stageAs: 'query/*'), path(reference_fasta, stageAs: 'reference/*'),
          path(reference_annotation)

    output:
    path "pfam_family_frequency.length_bin.tsv", emit: calls
    path "pfam_family_frequency.bins.tsv",       emit: table

    script:
    """
    no_search_baselines.py frequency --fasta ${query_fasta} \\
        --reference-fasta ${reference_fasta} \\
        --reference-annotation ${reference_annotation} \\
        --table-out pfam_family_frequency.bins.tsv \\
        --out pfam_family_frequency.length_bin.tsv
    """

    stub:
    """
    printf 'P1\\tPF00001\\t1\\t100\\t0.1\\tNA\\n' > pfam_family_frequency.length_bin.tsv
    printf 'bin\\tpfam_id\\n' > pfam_family_frequency.bins.tsv
    """
}

process buildDisorderTruth {
    tag "swissprot_disordered, swissprot_compbias"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    // buildSwissprotTruth reads the same flat file: 654.5 MB peak, 47.7 s (job 42866517).
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/truth", mode: 'copy'

    input:
    tuple path(sprot_dat), path(query_fasta)

    output:
    path "human_swissprot_disordered_truth.parquet", emit: disordered
    path "human_swissprot_compbias_truth.parquet",   emit: compbias
    path "swissprot_disorder_summary.json",          emit: summary

    script:
    """
    build_sprot_disorder_truth.py --sprot-dat ${sprot_dat} --query-fasta ${query_fasta} \\
        --disordered-out human_swissprot_disordered_truth.parquet \\
        --compbias-out   human_swissprot_compbias_truth.parquet \\
        --summary-out    swissprot_disorder_summary.json
    """

    stub:
    """
    touch human_swissprot_disordered_truth.parquet human_swissprot_compbias_truth.parquet
    echo '{}' > swissprot_disorder_summary.json
    """
}

process scoreBaselines {
    /*
     * One task per truth set: every baseline call file that can address that truth set,
     * scored by evaluate_domain_calls.py the way scoreHmmscanCeiling scores hmmscan
     * (--direct-annotation, --species all: no target proteome is read). Only the "off"
     * dedup mode, because transfer dedup acts on target-side transfers and there are none.
     */
    tag "${truth_set} (${tools.size()} baselines)"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    // scoreHmmscanCeiling, direct scoring on the same Pfam truth: 109.8 MB peak, 4.6 s
    // (job 42867710). The Pfam-N truth is the whole human proteome (44_315 instances), 18x
    // the Pfam table, and 4 GB still leaves a wide margin.
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search/calls",   mode: 'copy', pattern: '*.calls.parquet'
    publishDir "${params.outdir}/no_search/metrics", mode: 'copy', pattern: '*.metrics.parquet'
    publishDir "${params.outdir}/no_search/curves",  mode: 'copy', pattern: '*.curve.parquet'

    input:
    tuple val(truth_set), path(truth, stageAs: 'truth/*'), val(tools), val(variants),
          path(calls, stageAs: 'calls*/*'), path(covariates)

    output:
    path "*.metrics.parquet", arity: '1..*', emit: metrics
    path "*.calls.parquet",   arity: '1..*', emit: calls
    path "*.curve.parquet",   arity: '1..*', emit: curve

    script:
    def files = calls instanceof List ? calls : [calls]
    def rows = [tools, variants, files].transpose()
        .collect { t, v, c -> "${t}\t${v}\t${c}" }.join("\n")
    """
    cat > manifest.tsv << 'MANIFEST_EOF'
${rows}
MANIFEST_EOF
    evaluate_domain_calls.py \\
        --manifest     manifest.tsv \\
        --species      all \\
        --truth        ${truth} \\
        --direct-annotation \\
        --covariates   ${covariates} \\
        --min-overlap  ${params.min_overlap} \\
        --strict-iou   ${params.strict_iou} \\
        --dedup-transfer-modes off \\
        --truth-set    ${truth_set} < /dev/null
    """

    stub:
    def stems = [tools, variants].transpose().collect { t, v -> "${truth_set}.${t}.${v}.all" }
    """
    for s in ${stems.join(' ')}; do
        touch \$s.metrics.parquet \$s.calls.parquet \$s.curve.parquet
    done
    """
}

process restrictBaselineTruth {
    /*
     * The Pfam-N truth table is built from the whole human annotation: 44_315 regions on
     * 18_724 proteins, of which the 998 midi-plus queries hold 2_218 on 966. Scored as it
     * stands, recall is divided by regions nobody searched (memory note and PR 165, which
     * adds restrictTruthToQueries to the main workflow). The 2026-10-19 run of this entry
     * scored the Pfam family frequency baseline against the whole table and got Fmax 0.002;
     * against the queries' own rows it is 0.035.
     */
    tag "${truth_set}"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2

    input:
    tuple val(truth_set), path(truth, stageAs: 'full/*'), path(query_fasta)

    output:
    tuple val(truth_set), path("human_${truth_set}_truth.queries.parquet")

    script:
    """
    no_search_baselines.py restrict --truth ${truth} --fasta ${query_fasta} \\
        --out human_${truth_set}_truth.queries.parquet
    """

    stub:
    """
    touch human_${truth_set}_truth.queries.parquet
    """
}

process aggregateNoSearch {
    tag "no-search baselines"
    label 'no_search'
    container params.kmerseek_image
    cpus 1
    memory { 4.GB * task.attempt }
    time   { 1.h * task.attempt }
    errorStrategy { retryOnKill(task) }
    maxRetries 2
    publishDir "${params.outdir}/no_search", mode: 'copy'

    input:
    path 'metrics/*'
    path applies

    output:
    path "no_search_baseline_metrics.parquet"

    script:
    """
    no_search_baselines.py concat --metrics-dir metrics --applies ${applies} \\
        --out no_search_baseline_metrics.parquet
    """

    stub:
    """
    touch no_search_baseline_metrics.parquet
    """
}

workflow noSearchBaselines {
    if (!params.baseline_run_dir) error "--baseline_run_dir: the finished run's results folder"
    def run_dir     = file(params.baseline_run_dir)
    def query_fasta = file("${params.qfo_dir}/Eukaryota/UP000005640_9606.fasta")
    def must = { f, what ->
        def p = f ? file(f) : null
        if (p == null || !p.exists()) error "no-search baselines: ${what} not found at ${f}"
        p
    }
    must(query_fasta, 'query FASTA')
    def covariates = must("${run_dir}/truth/human_query_covariates.parquet", 'query covariates')
    def applies    = must("${projectDir}/assets/no_search_baselines.tsv", 'applicability table')

    // (truth set, truth table): the same files the finished run scored every tool against.
    def truth_list = [
        tuple('pfam',      must("${run_dir}/truth/human_domain_truth.parquet", 'Pfam truth')),
        tuple('swissprot', must("${run_dir}/truth_swissprot/human_swissprot_truth.parquet",
                                'Swiss-Prot truth')),
    ]
    // Pfam-N's table covers the whole proteome, so it is cut to the queries first; the Pfam
    // and Swiss-Prot tables of the finished run already hold only the queries.
    pfamn_truth = params.pfamn_dir
        ? restrictBaselineTruth(Channel.of(tuple(
              'pfamn', must("${params.pfamn_dir}/human_pfamn_truth.parquet", 'Pfam-N truth'),
              query_fasta)))
        : Channel.empty()

    dis = buildDisorderTruth(
        Channel.of(tuple(must(params.swissprot_dat, 'Swiss-Prot flat file'), query_fasta)))
    disorder_truth = dis.disordered.map { t -> tuple('swissprot_disordered', t) }
        .mix(dis.compbias.map { t -> tuple('swissprot_compbias', t) })

    kd   = kdScan(query_fasta).calls
    freq = familyFrequency(Channel.of(tuple(
        query_fasta,
        must(params.baseline_reference_fasta, 'reference FASTA'),
        must(params.baseline_reference_annotation, 'reference Pfam annotation')))).calls
    iu   = iupredLong(Channel.of(tuple(query_fasta,
                                       must(params.iupred_dir, 'IUPred folder')))).scores
    mp   = metapredictScores(query_fasta).scores
    sg   = segmasker(query_fasta).intervals
    per_residue = baselineCalls(
        iu.map { f -> tuple('iupred', f) }
          .mix(mp.map { f -> tuple('metapredict', f) })
          .mix(sg.map { f -> tuple('seg', f) })
    ).calls

    // Every call file is <tool>.<variant>.tsv; the applicability table says which truth
    // sets each (tool, variant) is scored against. A file the table does not list is an
    // error, not a silent drop.
    def table = applies.readLines().drop(1).findAll { it.trim() }.collect { it.split('\t') }
    scored_in = kd.flatten().mix(freq, per_residue.flatten())
        .flatMap { f ->
            def stem    = f.name.replaceAll(/\.tsv$/, '')
            def tool    = stem.tokenize('.')[0]
            def variant = stem.substring(tool.length() + 1)
            def sets = table.findAll { it[0] == tool && it[1] == variant }
                            .collect { it[3] }.unique()
            if (!sets) error "no-search baselines: ${f.name} is not in ${applies.name}"
            sets.collect { ts -> tuple(ts, tool, variant, f) }
        }
        .groupTuple()
        .join(Channel.fromList(truth_list).mix(disorder_truth, pfamn_truth))
        .map { ts, tools, variants, files, truth ->
            tuple(ts, truth, tools, variants, files, covariates) }

    scored = scoreBaselines(scored_in)
    aggregateNoSearch(scored.metrics.flatten().collect(), applies)
}


// The full matrix assigns each target to one producer. Consumers never invoke
// kmerseekIndex: an absent or incomplete shared entry is an error.
def crossMatrixInputs = { species, encodings, indexRoot, readOnly ->
    if (!params.cross_species || !params.kmerseek_combos || !params.kmerseek_extend)
        error 'Cross-matrix entries require cross_species, explicit combos and extension'
    def seen = [] as Set
    species.collectMany { sp ->
        params.kmerseek_combos.toString().tokenize(',').collect { spec ->
            def (cli, kval) = spec.split(':')
            def enc = encodings.find { it[0] == cli }
            if (!enc) error "Unknown cross-matrix encoding ${cli}"
            def k = kval as int
            def label = enc[1]
            if (!seen.add([sp.label, label, k])) error 'Duplicate cross-matrix setting'
            def fasta = file("${params.qfo_dir}/${sp.subdir}/${sp.proteome}_${sp.taxon}.fasta")
            def ka = extendPenalty(label)
            if (!ka) error "Cross-matrix extension lacks a penalty for ${label}"
            def name = "${sp.label}.${label}.k${k}.lcfalse" +
                FitCache.indexSuffix(ka, extendXdrop(ka), kaQueries(label, k), params.kmerseek_image) + '.kmerseek.rocksdb'
            CrossSpecies.checkIndex(file(indexRoot), name,
                [target_sha256: CrossSpecies.sha256(fasta), image: params.kmerseek_image,
                 pr_same_from: params.pr_same_from, exact_flags: params.kmerseek_exact_flags], readOnly)
            tuple(sp.label, fasta, cli, label, k, false, params.kmerseek_image, ka)
        }
    }
}

workflow crossSpeciesIndexes {
    inputs = Channel.fromList(crossMatrixInputs(SPECIES, KNOWN_ENCODINGS, KMERSEEK_INDEX_CACHE, false))
    kmerseekIndex(inputs)
}

workflow crossSpeciesUnscored {
    def queryFasta = file("${params.qfo_dir}/${QUERY.subdir}/${QUERY.proteome}_${QUERY.taxon}.fasta")
    def truthHash = { sp ->
        def p = file("${params.annotations}/${sp.label}_pfam_domains.parquet")
        p.exists() ? CrossSpecies.sha256(p) : null
    }
    if (SPECIES.size() != 1 || (truthHash(QUERY) && truthHash(SPECIES[0])))
        error 'Unscored entry requires one pair with missing query or target Pfam truth'
    CrossSpecies.check(file(params.outdir),
        [query_species: params.query_species, query_sha256: CrossSpecies.sha256(queryFasta),
         query_truth_sha256: truthHash(QUERY), image: params.kmerseek_image,
         pr_same_from: params.pr_same_from,
         search_settings: [extend: params.kmerseek_extend, exact_flags: params.kmerseek_exact_flags,
            threshold: params.threshold, min_shared_kmers: params.min_shared_kmers,
            max_query_pvalue: params.max_query_pvalue, min_region_score: params.min_region_score],
         scoring_status: 'missing_truth',
         targets: SPECIES.collect { sp ->
            [species: sp.label,
             fasta_sha256: CrossSpecies.sha256(file("${params.qfo_dir}/${sp.subdir}/${sp.proteome}_${sp.taxon}.fasta")),
             truth_sha256: truthHash(sp)] }])
    inputs = Channel.fromList(crossMatrixInputs(SPECIES, KNOWN_ENCODINGS, KMERSEEK_INDEX_CACHE, true))
        .map { species, fasta, cli, label, k, lc, image, ka ->
            def name = "${species}.${label}.k${k}.lcfalse" +
                FitCache.indexSuffix(ka, extendXdrop(ka), kaQueries(label, k), image) + '.kmerseek.rocksdb'
            FitCache.checkSearch(file("${params.outdir}/kmerseek"),
                "${params.query_species}_vs_${species}.${label}.k${k}.lcfalse",
                FitCache.searchSettings(name, params.threshold, params.min_shared_kmers,
                    params.max_query_pvalue, params.min_region_score))
            tuple(species, cli, label, k, false, fasta.size(), file("${KMERSEEK_INDEX_CACHE}/${name}"), queryFasta, image, ka)
        }
    kmerseekSearch(inputs)
}
