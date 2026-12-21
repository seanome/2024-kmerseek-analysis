nextflow.enable.dsl=2
include { runPair as runSmallPair; runPair as runLargePair } from './pair'
params.plan = null
if (!params.plan) error '--plan is required'
def planFile=file(params.plan, checkIfExists:true)
def plan=new groovy.json.JsonSlurper().parse(planFile.toFile())
params.matrix_repo=plan.repo
params.matrix_large_slots=plan.resource_summary.large_slots
params.matrix_small_slots=plan.resource_summary.small_slots

process buildTargetIndexes {
    tag "${meta.label}"
    cpus { meta.cpus }
    memory { "${meta.memory_gb} GB" }
    time { "${meta.hours}h" }
    input:
    val meta
    path planJson
    output:
    tuple val(meta.label), path('index-receipt.json')
    script:
    """
    python3 '${plan.repo}/scripts/qfo06-cross-species/worker.py' index --plan '${planJson}' --target '${meta.label}'
    """
}

process summarizeMatrix {
    cpus 1
    memory '4 GB'
    time '1h'
    input:
    path receipts
    path planJson
    output:
    path 'matrix-summary.json'
    publishDir (plan.summary_dir ?: plan.root), mode: 'copy'
    script:
    """
    python3 '${plan.repo}/scripts/qfo06-cross-species/summarize_matrix.py' '${planJson}' . matrix-summary.json
    """
}

workflow {
    targets=Channel.fromList(plan.targets)
    indexes=buildTargetIndexes(targets,Channel.value(planFile))
    pairs=Channel.fromList(plan.pairs).map { p -> tuple(p.target,p) }
    ready=pairs.combine(indexes,by:0).map { target,p,receipt -> tuple(p,receipt) }
        .branch { p, receipt -> large: p.large; small: true }
    small=runSmallPair(ready.small,Channel.value(planFile),Channel.value(plan.repo))
    large=runLargePair(ready.large,Channel.value(planFile),Channel.value(plan.repo))
    summarizeMatrix(small.mix(large).collect(),Channel.value(planFile))
}
