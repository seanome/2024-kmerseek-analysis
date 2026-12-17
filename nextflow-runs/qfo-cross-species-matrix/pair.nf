process runPair {
    tag "${meta.query} vs ${meta.target}"
    cpus { meta.cpus }
    memory { "${meta.memory_gb} GB" }
    time { "${meta.hours}h" }
    input:
    tuple val(meta), path(indexReceipt)
    path planJson
    val repo
    output:
    path 'pair-receipt.json'
    script:
    """
    python3 '${repo}/scripts/qfo06-cross-species/worker.py' pair --plan '${planJson}' --query '${meta.query}' --target '${meta.target}' --receipt '${indexReceipt}'
    """
}
