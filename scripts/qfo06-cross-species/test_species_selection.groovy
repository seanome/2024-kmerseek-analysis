// Execute the production registry selection block without running a workflow.
def root = new File(args[0])
def source = new File(root, 'nextflow-runs/qfo-pfam-region-benchmark/main.nf').text
def registry = new File(root, 'nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv')
def start = source.indexOf('def registry_file =')
def end = source.indexOf('if (SPECIES.isEmpty())', start)
assert start > 0 && end > start
def block = source.substring(start, end) + '\nreturn SPECIES*.label\n'
def choose = { query, target, cross ->
    def params = [species_registry: registry.path, query_species: query,
        cross_species: cross, target_species: target, species: null,
        skip_baselines: true, skip_multiqc: true, run_hmmscan: false,
        bpe_tokenizer: null, fetch_structures: false, pfamn_dir: null,
        mcsa_dir: null, swissprot_dat: null]
    def binding = new Binding([params: params, file: { new File(it.toString()) },
        error: { message -> throw new IllegalArgumentException(message.toString()) }])
    new GroovyShell(binding).evaluate(block)
}
assert choose('mouse', 'ecoli', true) == ['ecoli']
assert choose('mouse', 'human', true) == ['human']
assert choose('ecoli', 'mouse', true) == ['mouse']
def all = choose('mouse', 'all', true)
assert all.size() == 77 && !all.contains('mouse') && !all.contains('botryllus')
assert choose('human', null, false).size() == 9
try {
    choose('mouse', 'mouse', true)
    assert false: 'Self-species request accepted'
} catch (IllegalArgumentException expected) { }
println 'PASS: non-human queries, human target, all 77 other species, legacy defaults, self rejection'
