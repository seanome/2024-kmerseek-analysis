def repo = new File(args[0])
def source = new File(repo, 'nextflow-runs/qfo-pfam-region-benchmark/main.nf').text
def start = source.indexOf('def crossMatrixInputs = {')
assert start >= 0
String block = source.substring(start, source.indexOf('workflow crossSpeciesIndexes', start))
def prefix = '''
import java.nio.file.Paths
import java.nio.file.Files
params = [cross_species:true,kmerseek_combos:'protein20:7',kmerseek_extend:true,
    kmerseek_image:'image@sha256:'+('a'*64), pr_same_from:'region-length-scaled', kmerseek_exact_flags:false]
def root=Files.createTempDirectory('matrix-inputs')
params.qfo_dir=root.toString()
Files.createDirectories(root.resolve('Eukaryota'))
root.resolve('Eukaryota/UP1_1.fasta').toFile().text='>a\\nACDE\\n'
def file(path) { Paths.get(path.toString()) }
def tuple(Object... args) { args.toList() }
def error(text) { throw new IllegalArgumentException(text.toString()) }
def extendPenalty = { label -> '0.14' }
def extendXdrop = { c -> '0.7' }
def kaQueries = { label, k -> 500 }
'''
def suffix = '''
def species=[[label:'human',subdir:'Eukaryota',proteome:'UP1',taxon:'1']]
def encodings=[['protein20','protein20']]
def inputs=crossMatrixInputs(species,encodings,root.resolve('indexes'),false)
assert inputs.size()==1 && inputs[0][2]=='protein20' && inputs[0][7]=='0.14'
try { crossMatrixInputs(species,encodings,root.resolve('indexes'),true); assert false }
catch (IllegalStateException expected) { }
params.kmerseek_combos='protein20:7,protein20:7'
try { crossMatrixInputs(species,encodings,root.resolve('indexes'),false); assert false }
catch (IllegalArgumentException expected) { }
'''
new GroovyShell(this.class.classLoader).evaluate(prefix + block + suffix)
println 'PASS: production input closure captures calibration, rejects duplicates and incomplete read-only indexes'
