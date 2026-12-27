nextflow.enable.dsl=2
include { scoreTransfers } from '../../nextflow-runs/time-split-pfam/main'
workflow {
    def root = file(params.pilot_results)
    def selected = file(params.validation_settings).readLines().drop(1).findAll { it }.collect { it.split('\t').toList() }
    def transfers = selected.collectMany { a, k, c -> file("${root}/kmerseek/${a}.k${k}.*.transfers.tsv.gz") as List }
    def stats = selected.collectMany { a, k, c -> file("${root}/kmerseek/${a}.k${k}.*.stats.tsv") as List }
    def bin = file("${projectDir}/../../nextflow-runs/time-split-pfam/bin")
    scoreTransfers(transfers, stats,
        file("${root}/mmseqs2/*.gz"), file("${root}/phmmer/*.gz"), file("${root}/hmmscan/*.gz"),
        file(params.inputs), file(params.reference_dir), file(params.validation_settings),
        file("${bin}/score_transfers.py"), file("${bin}/time_split_common.py"), file("${bin}/search_coverage.py"))
}
