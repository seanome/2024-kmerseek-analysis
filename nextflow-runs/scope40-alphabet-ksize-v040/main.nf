#!/usr/bin/env nextflow

/*
 * SCOPe40 all-vs-all with kmerseek 0.4.0: every alphabet at every k from notebook 274's
 * k_min to k_max, each searched with six settings, and every output score column turned
 * into family, superfamily and fold sensitivity (the FoldSeek/TEA
 * sensitivity-up-to-the-first-false-positive AUC of notebooks 066/075).
 *
 * The settings come from assets/settings_per_alphabet.tsv (scripts/scope40_v040_settings.py):
 *   exact            no extension; regions are maximal runs of shared k-mers
 *   c_min            extension at mismatch penalty C = s2 / (1 - s2): no lambda on average,
 *                    so mostly no E-value
 *   c_min_x1.1       1.1 x c_min, just above that floor
 *   c_opt            the alphabet's log-odds penalty at equal class shares
 *   c_max            the largest log-odds penalty over its classes at Swiss-Prot shares
 *   c2               C = 2, kmerseek's own default
 * funcgroups8 has no measured kappa, so no c_opt and no c_max.
 *
 * One index per alphabet-ksize pair, carrying one Karlin-Altschul fit per penalty. A fit
 * kmerseek refuses (too few score bins) stores nothing; that setting's search is then
 * refused and recorded as `nofit`, never as zero hits.
 *
 * Search and scoring are one task. At the low k-sizes one search writes up to ~30 GB of
 * region rows (funcgroups8 k7, measured 2026-10-02), so the rows are never stored: they
 * stream through bin/collapse_pairs.awk, which keeps one row per protein pair with each
 * score at its best region, and the task deletes that table once it is scored.
 *
 * Usage (see the Makefile):
 *   nextflow run main.nf -profile sherlock --fasta /path/astral-...-40-2.08.fa --outdir ...
 *   nextflow run main.nf -profile standard --pairs protein20:5 --settings_only exact,c2
 *
 * Chance controls: --shuffle_queries or --reverse_queries searches shuffled or reversed copies
 * of the queries against the same indexes of the real sequences.
 */

def home = System.getProperty('user.home')

params.fasta    = "${home}/data/scope/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"
params.outdir   = "${home}/data/scope/results-scope40-alphabet-ksize-v040"
params.settings = "${projectDir}/assets/settings_per_alphabet.tsv"
// The FoldSeek SCOPe40 result from the TEA paper (Weiss et al. 2023). Its queries are the
// reference set for the _ref AUCs: every one of them counts, a query kmerseek returns
// nothing for scores 0. Committed in the repo's data/ directory.
params.ref_rocx = "${projectDir}/../../data/tea_scope40_rocx_files/foldseek.rocx"
// The shared scoring module the notebooks use, staged into the task so the pipeline and
// notebooks 066/075 compute the AUC with the same code.
params.scope_utils = "${projectDir}/../../notebooks/scope_kmerseek_utils.py"
// Also publish each search's full hit list: one row per query-target pair kmerseek reported,
// with every score column (parquet; the largest 0.4.0 search had 143 million pairs). Off by
// default; the Makefile's v050 targets turn it on.
params.publish_pairs = false

// Subsets, for a test run: comma lists, empty = everything in the settings table.
params.alphabets     = ''
params.ksizes        = ''
params.settings_only = ''
// Exact alphabet:k pairs, e.g. protein20:5,gbmr7:35. Combined with the three above.
params.pairs         = ''

// k-sizes below an alphabet's k_min (notebook 277: the best k was k_min for 10 of 19
// alphabets). k_below more k-sizes under k_min for each alphabet in k_below_alphabets
// (comma list, empty = every alphabet), never under min_seed_bits bits per k-mer
// (k x log2 classes). only_below_kmin runs just those added k-sizes.
params.k_below           = 0
params.k_below_alphabets = ''
params.min_seed_bits     = 15
params.only_below_kmin   = false
// Least memory a search asks for when its k is under every k measured for its alphabet: the
// growth factor there comes from two measurements only. At 17 bits per k-mer the HP
// searches peaked at 8 GB (Sherlock, 2026-10-10), and protein20 k4 is 17.3 bits.
params.below_measured_min_gb = 16

// Score each search by sequence identity band too, on these aligned pairs
// (assets/scope40_pair_identity.tsv.gz, scripts/scope40_pair_identity_asset.py). Empty = off.
params.pair_identity = ''
// Where indexes are stored and looked up (storeDir). A new outdir can point this at an
// earlier run's indexes so they are not built again.
params.index_dir     = ''

// Chance control: search shuffled copies of the queries against the real database. Each
// query is shuffled on its own and keeps its name, so its SCOP labels still apply and every
// hit it ranks above a false positive is chance. shuffle_k 2 keeps each query's dipeptide
// counts (and so its residue and H/P composition); 1 keeps residue counts only. The shuffle
// is the low-complexity null's script (Altschul-Erikson), staged from that pipeline.
params.shuffle_queries = false
// Exact searches, as alphabet:k:setting (e.g. protein20:5:c_max), combined with the subsets
// above. With combine, these searches keep their pair tables and combineAlphabets scores
// them together: best of N, rank fusion and the union upper limit (bin/combine_alphabets.py).
params.searches = ''
params.combine  = false
params.combine_memory = '64 GB'
// Keep each query's hits only up to its first different-class hit before combining (exact on
// the database scale; rank fusion and the reported-pairs scale are left out). For searches with
// tens of millions of pairs.
params.combine_truncate = false
params.shuffle_k       = 2
params.shuffle_seed    = 1
params.shuffle_script  = "${projectDir}/../scope40-lowcomplexity-null/bin/shuffle_fasta.py"
// A second chance control: search each query written backwards (bin/reverse_fasta.py) against
// the real database. A reversed protein keeps its residues, its length and its runs of repeated
// residues, and was not made by evolution, so its hits are counted as chance (the reversed
// decoys of mass-spectrometry searches). Queries keep their names, as with shuffle_queries.
// One or the other: both on stops the run.
params.reverse_queries = false

// The build of kmerseek's v0.4.0 tag (0aed5ca), the image the dark-set 0.4 runs use.
params.kmerseek_image = 'docker.io/olgabot/kmerseek:0.4.0-rc5'
// kmerseek 0.5.0 extends by default: a search with no penalty flag uses the penalty of the
// index's fit (2 unless told otherwise). With this on, the `exact` setting passes
// --extend-mismatch-penalty 0, which 0.5.0 documents as "keeps them exact". 0.4.0 needs no
// flag for exact matching, so it stays off for the 0.4.0 image. The Makefile's v050 targets
// turn it on together with the 0.5.0 image.
params.kmerseek_exact_flags = false
// How kmerseek 0.6.0 counts Pr(same), the chance two positions fall in the same class, for its
// E-values (--pr-same-from; kmerseek's default is region-length-scaled). Passed to index,
// calibrate and search, and written into every index name, so an index an older kmerseek built
// (it stores no rule and is searched as `region`) is never taken from index_dir. '' (the
// default here, for the 0.4.0 image above) passes no flag and leaves the name as it was. The
// Makefile's v060 targets set it with the 0.6.0 image.
params.pr_same_from = ''
// Masking stays off for the existing 23 alphabets.
params.remove_low_complexity = false
// Explicit first asks from masked cys2 history, never from another alphabet.
params.cys2_resource_asks = ''
// Goes into the names of the collected tables (scope40_<tag>_auc.tsv), so a table says
// which kmerseek version made it.
params.results_tag = 'v040'
// Alphabets with no measured run of their own borrow the first asks of a measured alphabet
// with the same number of letter classes ("new:measured,new:measured"). Without this an
// unmeasured alphabet asks for the largest value measured for any alphabet (dayhoff6 k6,
// over 100 GB), which waits for a large-memory node.
params.resources_like = 'massspec18:uniprot18,aro_hyd_arg_chg_pol5:wwmj5,aro_hyd_chg_pol4:polarity4,hp_pbotc_1st_ed_hpc3:hp_lehninger_hpc3'

// kmerseek search's own defaults, written out so the command line says what ran.
params.threshold        = 0.0
params.min_shared_kmers = 2
params.max_query_pvalue = 0.05
params.min_region_score = 1.3

// X-drop scales with C so the walk ends after the same run of mismatches: X = 4 C,
// 8 at C = 2 (as in the dark-set pipeline).
params.xdrop_per_penalty = 4
params.chain_max_gap     = 30
params.chain_max_shift   = 10
// Karlin-Altschul fit queries, the dark-set rule: 500 up to 30 bits per seed
// (k x log2 classes), doubling every 3 bits above, capped at 3000.
params.ka_queries                   = 500
params.ka_queries_bits_base         = 30
params.ka_queries_bits_per_doubling = 3
params.ka_queries_max               = 3000

// Measured peak memory and run time per process and pair (tools/measure_resources.py).
params.resources_measured = "${projectDir}/assets/resources_measured.tsv"

// max_forks, submit_rate_limit and queue_size are in nextflow.config: the sherlock profile
// reads them, and the config is parsed before this file.

SETTING_NAMES = ['exact', 'c_min', 'c_min_x1.1', 'c_opt', 'c_max', 'c2']

// ---- the settings table -----------------------------------------------------------------

def settingsTable() {
    def lines = file(params.settings).readLines().findAll { it.trim() && !it.startsWith('#') }
    def header = lines[0].split('\t') as List
    lines.drop(1).collect { line ->
        def f = line.split('\t', -1) as List
        [header, f].transpose().collectEntries { it }
    }
}

def csvList(v) { v.toString().tokenize(',')*.trim().findAll { it } }

// Every [alphabet, ksize, [[setting, penalty string or '' for exact], ...]] the run covers.
def resolvePairs() {
    def table = settingsTable()
    def wantA = csvList(params.alphabets)
    def wantK = csvList(params.ksizes).collect { it as int }
    def wantS = csvList(params.settings_only)
    def wantPairs = csvList(params.pairs)
    def unknownA = wantA - table*.alphabet
    if (unknownA) error "--alphabets: not in ${params.settings}: ${unknownA.join(', ')}"
    def unknownS = wantS - SETTING_NAMES
    if (unknownS) error "--settings_only takes ${SETTING_NAMES.join(', ')}, not ${unknownS.join(', ')}"
    def wantSearch = csvList(params.searches)
    def belowA = csvList(params.k_below_alphabets)
    def unknownB = belowA - table*.alphabet
    if (unknownB) error "--k_below_alphabets: not in ${params.settings}: ${unknownB.join(', ')}"
    table.findAll { !wantA || it.alphabet in wantA }.collectMany { row ->
        def settings = SETTING_NAMES.findAll { s -> s == 'exact' || row[s] }
                                    .findAll { s -> !wantS || s in wantS }
                                    .collect { s -> [s, s == 'exact' ? '' : row[s]] }
        def keepSearch = { k, s -> !wantSearch || "${row.alphabet}:${k}:${s}".toString() in wantSearch }
        int kMin = row.k_min as int
        int below = (!belowA || row.alphabet in belowA) ? (params.k_below as int) : 0
        def added = ((kMin - below)..<kMin).findAll { k ->
            below > 0 && k > 0 && k * Math.log(alphabetClasses(row.alphabet)) / Math.log(2) >= (params.min_seed_bits as double)
        }
        def ks = row.ksizes ? csvList(row.ksizes).collect { it as int } :
            (params.only_below_kmin ? added : added + ((kMin)..(row.k_max as int)).toList())
        ks.findAll { k -> !wantK || k in wantK }
            .findAll { k -> !wantPairs || "${row.alphabet}:${k}".toString() in wantPairs }
            .collect { k -> [row.alphabet, k, settings.findAll { s, c -> keepSearch(k, s) }] }
            .findAll { it[2] }
    }
}

def alphabetClasses(String alphabet) {
    def m = alphabet =~ /(\d+)$/
    if (!m) error "cannot read the class count off alphabet name '${alphabet}'"
    m[0][1] as int
}

def kaQueriesFor(String alphabet, int ksize) {
    int nq = params.ka_queries as int
    double bits = ksize * Math.log(alphabetClasses(alphabet)) / Math.log(2)
    double base = params.ka_queries_bits_base as double
    if (bits <= base) return nq
    // Capped while still a double: at gbmr7 k35 (98 bits) the doubling alone is 2^23, and
    // rounding that to an int first overflowed to --ka-queries -761938446.
    double n = nq * Math.pow(2.0d, (bits - base) / (params.ka_queries_bits_per_doubling as double))
    (int) (Math.round(Math.min(params.ka_queries_max as double, n) / 50.0d) * 50)
}

// The label of a chance-control query set, '' for the real queries. It goes into the
// `queries` column of the score tables (--query-set).
def querySetLabel() {
    if (params.shuffle_queries) return "shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}".toString()
    params.reverse_queries ? 'reversed' : ''
}

def xdropFor(String penalty) {
    String.format('%.3f', (params.xdrop_per_penalty as double) * (penalty as double))
}

// ---- memory and time --------------------------------------------------------------------
//
// Sized from measured runs (params.resources_measured, written by `make measure-resources`
// from every trace file). The first attempt asks for 1.5x the measured peak (see askFor),
// never under the floor; time is 3x the measured run time, never under 1 h. A retry
// doubles both.
def measured() {
    def f = file(params.resources_measured)
    if (!f.exists()) return [:]
    def rows = f.readLines().findAll { it.trim() && !it.startsWith('#') }
    def h = rows[0].split('\t') as List
    rows.drop(1).collect { [h, it.split('\t') as List].transpose().collectEntries { it } }
        .groupBy { it.process + '|' + it.alphabet }
}

// Memory and run time fall as k grows, so the nearest measured k at or below this one is an
// upper bound. With none at or below (this k is under the alphabet's lowest measured k, or
// the alphabet was not measured), the largest value measured for any alphabet is used.
// Only completed tasks count: a memory kill says only "more than it asked", so a pair whose
// own measurement was a kill falls back to the largest completed value.
def askFor(String process, String alphabet, int ksize, String what, double floor, int attempt) {
    if (alphabet == 'cys2') {
        def row = cys2Ask(process, ksize)
        // timeFor multiplies by two; time_h already contains a first ask.
        double value = what == 'peak_gb' ? row.memory_gb as double : (row.time_h as double) / 2
        return Math.min(what == 'peak_gb' ? 500 : 24, value * Math.pow(2, attempt - 1))
    }
    def all = measured().collectEntries { key, rows -> [key, rows.findAll { it.evidence == 'completed' }] }
    def like = csvList(params.resources_like).collectEntries { it.tokenize(':') }
    def rows = all[process + '|' + alphabet] ?: (all[process + '|' + like[alphabet]] ?: [])
    def below = rows.findAll { (it.ksize as int) <= ksize }
    def lowest = rows.sort(false) { it.ksize as int }.take(2)
    double ref
    boolean extrapolated = false
    if (below) {
        ref = below.max { it.ksize as int }[what] as double
    } else if (lowest.size() == 2) {
        // Under the alphabet's lowest measured k: grow by the factor measured between its two
        // lowest k-sizes, once per step down (at least 1). On the 2026-10-10 Sherlock run this
        // factor was 1.5-1.8 for the HP alphabets and 2-8 for the larger ones.
        double v0 = lowest[0][what] as double, v1 = lowest[1][what] as double
        double step = v1 > 0 ? Math.max(1.0d, v0 / v1) : 1.0d
        ref = v0 * Math.pow(step, (lowest[0].ksize as int) - ksize)
        extrapolated = true
    } else {
        ref = all.findAll { it.key.startsWith(process + '|') }.values().flatten()
                 .collect { it[what] as double }.max() ?: 0.0d
    }
    if (extrapolated && what == 'peak_gb' && process == 'searchAndScore') floor = Math.max(floor, params.below_measured_min_gb as double)
    Math.max(floor, 1.5 * ref) * Math.pow(2, attempt - 1)
}

def timeFor(String process, String alphabet, int ksize, int attempt) {
    double h = askFor(process, alphabet, ksize, 'realtime_h', 0.0, 1) * 2
    Math.min(48, (int) Math.ceil(Math.max(1.0d, h) * Math.pow(2, attempt - 1))) + 'h'
}

// The --pr-same-from flag, and the index name, which says which rule the index holds.
def prSameFlag() { params.pr_same_from ? "--pr-same-from ${params.pr_same_from}" : '' }
// Index takes a bool switch; search accepts an explicit bool value.
def lowComplexityFlag(boolean indexing = false) {
    params.remove_low_complexity ? '--remove-low-complexity' + (indexing ? '' : ' true') : ''
}
def cys2Ask(String process, int ksize) {
    if (!params.remove_low_complexity) error 'cys2 requires --remove_low_complexity true'
    if (!params.cys2_resource_asks) error 'cys2 requires --cys2_resource_asks from measure-cys2-resources'
    def lines = file(params.cys2_resource_asks).readLines().findAll { it.trim() && !it.startsWith('#') }
    def header = lines[0].split('\t') as List
    def rows = lines.drop(1).collect { [header, it.split('\t', -1) as List].transpose().collectEntries { it } }
    def matches = rows.findAll { it.process == process && it.alphabet == 'cys2' && (it.ksize as int) == ksize }
    if (matches.size() != 1) error "need one masked cys2 resource ask for ${process} k${ksize}"
    def row = matches[0]
    double memory = row.memory_gb as double, hours = row.time_h as double
    if (row.remove_low_complexity != 'true' || !row.source?.trim() ||
        !(memory > 0 && memory <= 500) || !(hours > 0 && hours <= 48))
        error "invalid masked cys2 resource ask for ${process} k${ksize}"
    row
}
def indexName(alphabet, ksize) {
    def rule = params.pr_same_from ? ".pr-same-from-${params.pr_same_from}" : ''
    def mask = params.remove_low_complexity ? '.nolowcomplexity' : ''
    "scope40.${alphabet}.k${ksize}${rule}${mask}.kmerseek.rocksdb"
}

// ---- processes --------------------------------------------------------------------------

// The SCOP labels of every domain, and the FASTA with each header cut to its domain id:
// kmerseek writes the whole header into query_name, and 3_138 of the 15_177 SCOPe40 headers
// hold a comma, which would shift every column of a comma-split row after it.
process prepareScope {
    publishDir params.outdir, mode: 'copy'
    container params.kmerseek_image

    input:
    path fasta

    output:
    path 'scope_domains.tsv', emit: domains
    path 'scope40.ids.fa',    emit: fasta

    script:
    """
    prepare_scope.py ${fasta} scope_domains.tsv scope40.ids.fa
    """
}

process shuffleQueries {
    publishDir params.outdir, mode: 'copy'
    container params.kmerseek_image

    input:
    path fasta
    path shuffle_script

    output:
    path "scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}.fa", emit: fasta
    path "scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}.report.tsv", emit: report

    script:
    def stem = "scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}"
    """
    python3 ${shuffle_script} --input ${fasta} --output ${stem}.fa --seed ${params.shuffle_seed} \
        --shuffle-k ${params.shuffle_k} --report ${stem}.report.tsv
    """

    stub:
    def stem = "scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}"
    """
    cp ${fasta} ${stem}.fa
    echo stub > ${stem}.report.tsv
    """
}

// No stub block: the script is plain Python and takes a second, so `make stub` runs it for real.
process reverseQueries {
    publishDir params.outdir, mode: 'copy'
    container params.kmerseek_image

    input:
    path fasta

    output:
    path 'scope40.reversed.fa', emit: fasta

    script:
    """
    reverse_fasta.py --input ${fasta} --output scope40.reversed.fa
    """
}

process kmerseekIndex {
    tag "${alphabet}.k${ksize}${params.remove_low_complexity ? '.nolowcomplexity' : ''}"
    container params.kmerseek_image
    storeDir params.index_dir ?: "${params.outdir}/indexes"
    memory { askFor('kmerseekIndex', alphabet, ksize as int, 'peak_gb', 8, task.attempt) + ' GB' }
    time   { timeFor('kmerseekIndex', alphabet, ksize as int, task.attempt) }

    input:
    tuple val(alphabet), val(ksize), val(penalties), path(fasta)

    output:
    tuple val(alphabet), val(ksize), path("${indexName(alphabet, ksize)}")

    script:
    def idx  = indexName(alphabet, ksize)
    def nq   = kaQueriesFor(alphabet, ksize as int)
    def first = penalties ? "--extend-mismatch-penalty ${penalties[0]} --extend-xdrop ${xdropFor(penalties[0])} " +
                            "--ka-queries ${nq} --ka-survival-out ${idx}/ka_survival.C${penalties[0]}.csv"
                          : '--ka-queries 0'
    def more = penalties.drop(1).collect { c ->
        "kmerseek calibrate --target ${idx} ${prSameFlag()} --extend-mismatch-penalty ${c} --extend-xdrop ${xdropFor(c)} " +
        "--ka-queries ${nq} --ka-survival-out ${idx}/ka_survival.C${c}.csv 2>&1 | tee -a ${idx}/index.log"
    }.join('\n    ')
    // One empty file per penalty a fit was tried for, whether a fit was stored or refused
    // (a refused fit writes no ka_survival file). searchAndScore checks it.
    def tried = penalties.collect { c -> "touch ${idx}/calibrated.C${c}" }.join('\n    ')
    """
    set -euo pipefail
    mkdir -p ${idx}.tmp
    kmerseek index --alphabet ${alphabet} --ksize ${ksize} --scaled 1 \\
        --input ${fasta} --output ${idx} ${prSameFlag()} ${lowComplexityFlag(true)} ${first} 2>&1 | tee ${idx}.tmp/index.log
    mv ${idx}.tmp/index.log ${idx}/index.log && rmdir ${idx}.tmp
    ${more}
    ${tried}
    # Read-only files: a search that opened an index read-write would rewrite its
    # CURRENT and MANIFEST and cost every later search on it its cache. The directory
    # stays writable so storeDir can move it (dark-set lesson, 2026-09-19).
    chmod -R a-w ${idx}
    chmod u+w ${idx}
    """

    stub:
    """
    mkdir -p ${indexName(alphabet, ksize)}
    touch ${indexName(alphabet, ksize)}/CURRENT
    """
}

process searchAndScore {
    tag "${alphabet}.k${ksize}${params.remove_low_complexity ? '.nolowcomplexity' : ''}.${setting}"
    container params.kmerseek_image
    publishDir "${params.outdir}/scores", mode: 'copy', pattern: '*.{auc.tsv,bands.tsv,log,fit.txt}'
    publishDir "${params.outdir}/pairs",  mode: 'copy', pattern: '*.pairs.parquet', enabled: params.publish_pairs
    memory { askFor('searchAndScore', alphabet, ksize as int, 'peak_gb', 4, task.attempt) + ' GB' }
    time   { timeFor('searchAndScore', alphabet, ksize as int, task.attempt) }

    input:
    tuple val(alphabet), val(ksize), val(setting), val(penalty), path(index), path(fasta),
          path(domains), path(ref_rocx), path(utils), path(identity)

    output:
    path "${alphabet}.k${ksize}.${setting}.auc.tsv", emit: auc
    path "${alphabet}.k${ksize}.${setting}.bands.tsv", optional: true, emit: bands
    path "${alphabet}.k${ksize}.${setting}.log",     emit: log
    path "${alphabet}.k${ksize}.${setting}.fit.txt", optional: true, emit: fit
    path "${alphabet}.k${ksize}.${setting}.pairs.parquet", optional: true, emit: pairs

    script:
    def slug = "${alphabet}.k${ksize}.${setting}"
    def ext  = penalty ? "--extend-mismatch-penalty ${penalty} --extend-xdrop ${xdropFor(penalty)} --ka-queries 0 " +
                         "--chain-max-gap ${params.chain_max_gap} --chain-max-shift ${params.chain_max_shift}"
                       : (params.kmerseek_exact_flags ? '--extend-mismatch-penalty 0' : '')
    // 0.5.0 no longer stops when the index has no fit for this penalty: it extends without
    // one and ranks by another E-value. The index task leaves calibrated.C<penalty> for every
    // penalty it tried a fit for, so a missing file means this index was built for other
    // penalties (a reused storeDir entry, or one built before 2026-12-04), and the search
    // would differ from the one asked for without saying so. Only for 0.5.0 runs
    // (kmerseek_exact_flags): 0.4.0 stops by itself when the index has no fit, and the 0.4.0
    // indexes already stored were built before the index task wrote this file.
    def fitCheck = (penalty && params.kmerseek_exact_flags) ?"test -f ${index}/calibrated.C${penalty} || { echo 'index ${index} was not calibrated at penalty ${penalty}' >&2; exit 1; }" : ''
    def keep = (params.publish_pairs || params.combine) ? "--pairs-parquet ${slug}.pairs.parquet" : ''
    def score = "score_scope40_setting.py --domains ${domains} --ref-rocx ${ref_rocx} --utils ${utils} " +
                "--alphabet ${alphabet} --ksize ${ksize} --setting ${setting} --penalty '${penalty}' " +
                "--out ${slug}.auc.tsv --class-level" +
                (querySetLabel() ? " --query-set ${querySetLabel()}" : '') +
                (params.pair_identity ? " --pair-identity ${identity} --bands-out ${slug}.bands.tsv" : '')
    """
    set -euo pipefail
    # Which columns are scores and which way each ranks: one list, in the scoring script.
    score_scope40_setting.py --print-directions > directions.csv
    ${fitCheck}
    set +e
    kmerseek search --alphabet ${alphabet} --ksize ${ksize} \\
        --query ${fasta} --target ${index} ${ext} ${prSameFlag()} ${lowComplexityFlag()} \\
        --threshold ${params.threshold} --min-shared-kmers ${params.min_shared_kmers} \\
        --max-query-pvalue ${params.max_query_pvalue} --min-region-score ${params.min_region_score} \\
        2> ${slug}.log \\
      | collapse_pairs.awk directions.csv - > pairs.csv
    status=(\${PIPESTATUS[@]})
    set -e
    # A refused extension (no fit stored for this penalty) is a result, not a failure.
    if [ "\${status[0]}" -ne 0 ] && grep -q "no Karlin-Altschul fit" ${slug}.log; then
        rm -f pairs.csv
        ${score} --nofit
        exit 0
    fi
    [ "\${status[0]}" -eq 0 ] && [ "\${status[1]}" -eq 0 ] || exit 1
    ${score} --pairs pairs.csv --raw-rows "\$(cat raw_rows.txt)" ${keep}
    rm -f pairs.csv
    # Where the E-values came from, as kmerseek 0.5.0 reports it: a fit stored in the index,
    # or no fit (0.4.0 stops instead, handled above). One line, published with the log.
    { grep -m1 -i -E 'no fit \\(|stored in the index|fitted now' ${slug}.log || echo 'not reported'; } > ${slug}.fit.txt
    """

    stub:
    """
    printf 'alphabet\\tksize\\tsetting\\n${alphabet}\\t${ksize}\\t${setting}\\n' > ${alphabet}.k${ksize}.${setting}.auc.tsv
    ${params.pair_identity ? "cp ${alphabet}.k${ksize}.${setting}.auc.tsv ${alphabet}.k${ksize}.${setting}.bands.tsv" : ''}
    echo stub > ${alphabet}.k${ksize}.${setting}.log
    ${(params.publish_pairs || params.combine) ? "touch ${alphabet}.k${ksize}.${setting}.pairs.parquet" : ''}
    """
}

process combineAlphabets {
    publishDir params.outdir, mode: 'copy'
    container params.kmerseek_image
    memory params.combine_memory
    time '8h'

    input:
    path pair_tables
    path domains
    path ref_rocx
    path utils
    path identity

    output:
    path "scope40_${params.results_tag}_combined_auc.tsv"
    path "scope40_${params.results_tag}_combined_bands.tsv"

    script:
    def label = (querySetLabel() ? "--query-set ${querySetLabel()}" : '') +
                (params.combine_truncate ? ' --truncate' : '')
    """
    combine_alphabets.py --domains ${domains} --ref-rocx ${ref_rocx} --utils ${utils} \
        --pair-identity ${identity} --out-auc scope40_${params.results_tag}_combined_auc.tsv \
        --out-bands scope40_${params.results_tag}_combined_bands.tsv ${label} ${pair_tables}
    """

    stub:
    """
    touch scope40_${params.results_tag}_combined_auc.tsv scope40_${params.results_tag}_combined_bands.tsv
    """
}

process collectScores {
    publishDir params.outdir, mode: 'copy'
    container params.kmerseek_image

    input:
    path expected
    path tables
    path band_tables, stageAs: 'bands/*'

    output:
    path "scope40_${params.results_tag}_auc.tsv"
    path "scope40_${params.results_tag}_identity_bands.tsv", optional: true

    script:
    def bands = params.pair_identity ? "collect_scores.py ${expected} scope40_${params.results_tag}_identity_bands.tsv bands/*" : ''
    """
    collect_scores.py ${expected} scope40_${params.results_tag}_auc.tsv ${tables}
    ${bands}
    """
}

workflow {
    if (params.shuffle_queries && params.reverse_queries)
        error "--shuffle_queries and --reverse_queries are both on: a run searches one query set, so turn one off"
    def pairs = resolvePairs()
    if (!pairs) error "no alphabet-ksize pair matches --alphabets/--ksizes/--pairs"
    // Check before submitting any task; a missing ask cannot use a generic alphabet.
    pairs.findAll { it[0] == 'cys2' }.each { a, k, settings ->
        ['kmerseekIndex', 'searchAndScore'].each { p -> cys2Ask(p, k as int) }
    }
    def produced = pairs.collectMany { a, k, settings -> settings.collect { st, c -> "${a}:${k}:${st}".toString() } }
    def missingSearches = csvList(params.searches) - produced
    if (missingSearches) error "--searches not in the settings table or k range: ${missingSearches.join(', ')}"
    log.info "SCOPe40, image ${params.kmerseek_image}: ${pairs.size()} alphabet-ksize pairs, " +
             "${pairs.sum { it[2].size() }} searches" +
             (params.shuffle_queries ? ", queries shuffled (k ${params.shuffle_k}, seed ${params.shuffle_seed})" : '') +
             (params.reverse_queries ? ", queries reversed" : '')

    prepared = prepareScope(channel.fromPath(params.fasta, checkIfExists: true))
    fasta    = prepared.fasta.first()

    index_in = channel.fromList(pairs.collect { a, k, settings ->
        [a, k, settings.findAll { it[1] }.collect { it[1] }]
    }).combine(fasta)
    indexes = kmerseekIndex(index_in)

    // The index is always built from the real sequences; only the queries are shuffled or
    // reversed.
    queries = params.shuffle_queries
        ? shuffleQueries(fasta, channel.fromPath(params.shuffle_script, checkIfExists: true)).fasta.first()
        : (params.reverse_queries ? reverseQueries(fasta).fasta : fasta)
    settings_ch = channel.fromList(pairs.collectMany { a, k, settings -> settings.collect { s, c -> [a, k, s, c] } })
    scored = searchAndScore(settings_ch
        .combine(indexes, by: [0, 1])
        .combine(queries)
        .combine(prepared.domains)
        .combine(channel.fromPath(params.ref_rocx, checkIfExists: true))
        .combine(channel.fromPath(params.scope_utils, checkIfExists: true))
        // Without --pair_identity the task still needs a path; it is staged and not read.
        .combine(channel.fromPath(params.pair_identity ?: params.settings, checkIfExists: true)))

    // Every search the run was asked for, so collectScores can name any that never scored.
    expected = channel.fromList(pairs.collectMany { a, k, settings -> settings.collect { s, c -> "${a}\t${k}\t${s}\t${c}\n" } })
        .collectFile(name: 'expected_searches.tsv', seed: 'alphabet\tksize\tsetting\tpenalty\n', sort: false)
    // ifEmpty: if every search failed, the table is still written, every row `failed`.
    collectScores(expected, scored.auc.collect().ifEmpty([]), scored.bands.collect().ifEmpty([]))

    if (params.combine) {
        if (!params.pair_identity) error "--combine needs --pair_identity"
        combineAlphabets(scored.pairs.collect(), prepared.domains,
                         channel.fromPath(params.ref_rocx, checkIfExists: true),
                         channel.fromPath(params.scope_utils, checkIfExists: true),
                         channel.fromPath(params.pair_identity, checkIfExists: true))
    }
}
