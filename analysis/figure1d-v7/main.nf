#!/usr/bin/env nextflow
// Figure 1d v7: kmerseek 0.6.0 release searches of SCOPe40, streamed into reduce_regions.py.
//
// One task per (query set, setting): the release image's kmerseek searches the fixed queries
// against the existing RC1-built index (parity checked in docs/figure1d-v7/parity-pilot.md)
// with --max-evalue inf, and every region row goes straight into reduce_regions.py on the
// host Python (the release image has no Python). No region CSV is written to disk.
//
// Launch inside a Slurm job (jobs/run_searches.sbatch), never on a login node or the laptop.

nextflow.enable.dsl = 2

params.tasks        = null   // TSV: query_set, setting, alphabet, ksize, penalty, xdrop, mem_gb, time_h
params.fastas       = null   // TSV: query_set, fasta
params.index_dir    = "${System.getenv('SCRATCH')}/scope/results-scope40-alphabet-ksize-v060/indexes"
params.outdir       = "${System.getenv('SCRATCH')}/scope/results-scope40-v060-release-fig1d/searches"
params.image        = "${System.getenv('SCRATCH')}/apptainer-cache/docker.io-olgabot-kmerseek@sha256-9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6.img"
params.python       = "${System.getenv('SCRATCH')}/venvs/nb275/bin/python"
params.code         = "${projectDir}"
params.cpus         = 8
params.max_forks    = 12     // the limit in practice; nextflow.config's queueSize = 50 is never reached

def readTsv(path) {
    def lines = file(path).readLines().findAll { it.trim() && !it.startsWith('#') }
    def h = lines[0].split('\t') as List
    lines.drop(1).collect { [h, it.split('\t', -1) as List].transpose().collectEntries { it } }
}

// -resume does not notice a changed bin/reduce_regions.py, because it is not a task input. After
// changing it, first delete the launch folder's work/ and .nextflow/, and move ${params.outdir}
// aside: a task that fails publishes nothing, and bin/analyze.py would read the old file there.
process searchReduce {
    tag "${query_set}.${setting}"
    cpus params.cpus
    maxForks params.max_forks
    // First ask from the RC1 run's peaks, scaled to 5,713 of 15,177 queries (docs/figure1d-v7/parity-pilot.md);
    // a memory or time kill doubles both once. A scheduler kill reports Integer.MAX_VALUE or
    // null, not 128..143, so those count too. Anything else is not retried: it needs a look.
    memory { "${(mem_gb as double) * Math.pow(2, task.attempt - 1)} GB" }
    time   { "${Math.min(48, Math.ceil((time_h as double) * Math.pow(2, task.attempt - 1)) as int)}h" }
    errorStrategy {
        def s = task.exitStatus
        boolean killed = s == null || s == Integer.MAX_VALUE || (s >= 128 && s <= 143)
        killed && task.attempt < 2 ? 'retry' : 'ignore'
    }
    maxRetries 1
    publishDir "${params.outdir}/${query_set}", mode: 'copy'

    input:
    tuple val(query_set), val(setting), val(alphabet), val(ksize), val(penalty), val(xdrop),
          val(mem_gb), val(time_h), path(fasta)

    output:
    path "${setting}.*"

    script:
    def index = "${params.index_dir}/scope40.${alphabet}.k${ksize}.pr-same-from-region-length-scaled.kmerseek.rocksdb"
    """
    test -f ${index}/calibrated.C${penalty}
    export RAYON_NUM_THREADS=${task.cpus} POLARS_MAX_THREADS=4
    set +e
    apptainer exec ${params.image} kmerseek search --alphabet ${alphabet} --ksize ${ksize} \\
        --query ${fasta} --target ${index} \\
        --extend-mismatch-penalty ${penalty} --extend-xdrop ${xdrop} --ka-queries 0 \\
        --chain-max-gap 30 --chain-max-shift 10 --pr-same-from region-length-scaled \\
        --threshold 0.0 --min-shared-kmers 2 --max-evalue inf 2> ${setting}.log \\
      | ${params.python} ${params.code}/bin/reduce_regions.py --out-prefix ${setting}
    status=(\${PIPESTATUS[@]})
    set -e
    echo "kmerseek=\${status[0]} reducer=\${status[1]}" > ${setting}.status
    # Pass a kill on (137 memory, 140 time, ...) so errorStrategy retries it; `exit 1` would hide it.
    for s in "\${status[@]}"; do [ "\$s" -lt 128 ] || exit "\$s"; done
    for s in "\${status[@]}"; do [ "\$s" -eq 0 ] || exit "\$s"; done
    # kmerseek's own row count must equal what the reducer read.
    rows=\$(grep -m1 'Total CSV rows:' ${setting}.log | awk '{print \$NF}')
    ${params.python} -c "import json,sys; s=json.load(open('${setting}.summary.json')); sys.exit(0 if s['rows_read']==int('\$rows') else 'row count mismatch')"
    { grep -m1 'Karlin-Altschul' ${setting}.log || echo 'no Karlin-Altschul line'; } > ${setting}.fit.txt
    """
}

workflow {
    def fastas = readTsv(params.fastas).collectEntries { [it.query_set, file(it.fasta, checkIfExists: true)] }
    def rows = readTsv(params.tasks).collect { r ->
        tuple(r.query_set, r.setting, r.alphabet, r.ksize, r.penalty, r.xdrop, r.mem_gb, r.time_h, fastas[r.query_set])
    }
    searchReduce(Channel.fromList(rows))
}
