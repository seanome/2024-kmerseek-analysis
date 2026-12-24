nextflow.enable.dsl=2
params.seed = null
params.nodes = null
params.merged = null
params.manifest = null
params.qfo_dir = null
params.outdir = 'results'
params.labels = 'mouse,fly,ecoli'
params.family_limit = 100
params.query_limit = 1000

process RESOLVE_TAXONOMY {
    cpus 1
    memory '4 GB'
    publishDir "${params.outdir}/taxonomy", mode: 'copy'
    input:
    path seed
    path worker
    output:
    path 'taxonomy/taxonomy.tsv', emit: mapping
    path 'taxonomy/*', emit: audit
    script:
    """
    python3 ${worker} resolve --seed ${seed} --limit ${params.family_limit} --outdir taxonomy
    """
}

process TRAIN_MODELS {
    tag { key }
    cpus 2
    memory '4 GB'
    publishDir "${params.outdir}/models/${key}", mode: 'copy'
    input:
    tuple val(key), val(taxid)
    path taxonomy
    path seed
    path nodes
    path merged
    path worker
    output:
    tuple val(key), path('library')
    script:
    """
    mkdir library
    cd library
    python3 ../${worker} train --seed ../${seed} --limit ${params.family_limit} --taxonomy ../${taxonomy} --nodes ../${nodes} --merged ../${merged} --exclude ${taxid} --cpus ${task.cpus}
    """
}

process SEARCH_PROTEOMES {
    tag "${label}.${rank}"
    cpus 2
    memory '4 GB'
    publishDir "${params.outdir}/searches/${label}/${rank}", mode: 'copy'
    input:
    tuple val(key), val(label), val(rank), path(query), path(library)
    path worker
    output:
    path '*.tsv'
    path '*.json'
    path '*.log', optional: true
    script:
    """
    python3 ${worker} search --query ${query} --models ${library} --query-limit ${params.query_limit} --cpus ${task.cpus}
    """
}

workflow {
    for (name in ['seed','nodes','merged','manifest','qfo_dir']) {
        if (!params[name]) error "--${name} is required"
    }
    if (params.family_limit < 0 || params.query_limit < 0) error 'Limits must be nonnegative'
    def labels = params.labels.toString().tokenize(',')
    def lines = file(params.manifest).readLines()
    def headers = lines[0].split('\t', -1) as List
    def rows = lines.drop(1).findAll { it }.collect { line ->
        def values = line.split('\t', -1)
        headers.withIndex().collectEntries { h, i -> [(h):values[i]] }
    }.findAll { !labels || it.label in labels }
    if (!rows) error 'No query rows selected'
    def absent = labels - rows*.label.unique()
    if (absent) error "Unknown query labels: ${absent}"
    def queries = rows.collectEntries { r -> [(r.label):r.query_fasta] }
    def comparisons = rows.findAll { it.status == 'planned' }.collect { r ->
        tuple(r.model_key, r.label, r.excluded_rank, file("${params.qfo_dir}/${r.query_fasta}", checkIfExists:true))
    }
    comparisons += queries.collect { label, relative ->
        tuple('control', label, 'unfiltered', file("${params.qfo_dir}/${relative}", checkIfExists:true))
    }
    def clades = rows.findAll { it.status == 'planned' }.collect { tuple(it.model_key, it.excluded_taxid as Integer) }.unique()
    clades += [tuple('control', 0)]
    log.info "Requested ${rows.size()} comparisons; unavailable ${rows.count { it.status != 'planned' }}; libraries including control ${clades.size()}"
    log.info "Family limit ${params.family_limit}; query limit ${params.query_limit}; raw-score pilot only"
    def worker = file("${projectDir}/pfam_worker.py")
    RESOLVE_TAXONOMY(file(params.seed,checkIfExists:true), worker)
    TRAIN_MODELS(Channel.fromList(clades), RESOLVE_TAXONOMY.out.mapping.first(), file(params.seed),file(params.nodes,checkIfExists:true),file(params.merged,checkIfExists:true),worker)
    SEARCH_PROTEOMES(Channel.fromList(comparisons).combine(TRAIN_MODELS.out, by:0),worker)
}
