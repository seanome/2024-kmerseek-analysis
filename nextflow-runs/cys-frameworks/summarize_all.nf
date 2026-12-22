#!/usr/bin/env nextflow
nextflow.enable.dsl = 2
params.run = null
params.batches = null
params.summary_script = "${projectDir}/../../scripts/summarize_cys_rc1_preliminary.py"
params.queries = "${projectDir}/../../tables/cys_frameworks/queries.csv"
params.outdir = "${launchDir}/results"
process summarizeCompleted {
    tag "batch${batch}"
    container params.kmerseek_image
    cpus 8
    memory 48.GB
    time { minutes.min }
    errorStrategy 'terminate'
    publishDir params.outdir, mode: 'copy'
    input:
    tuple val(batch), path(manifest), val(minutes)
    path script
    path queries
    output:
    path "summary_${batch}"
    script:
    """
    export POLARS_MAX_THREADS=${task.cpus}
    python3 ${script} --run ${params.run} --queries ${queries} --out summary_${batch} --selection all --files ${manifest}
    """
}
workflow {
    batches = Channel.fromPath(params.batches).splitCsv(header:true)
        .map { row -> tuple(row.batch, file(row.manifest), row.minutes as Integer) }
    summarizeCompleted(batches, file(params.summary_script), file(params.queries))
}
