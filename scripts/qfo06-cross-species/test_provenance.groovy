def root = java.nio.file.Files.createTempDirectory('qfo-cross-check')
def f = root.resolve('query.fa')
f.toFile().text = '>mouse\nACDE\n'
def a = CrossSpecies.sha256(f)
f.toFile().text = '>mouse\nACDF\n'
assert a != CrossSpecies.sha256(f)
def out = root.resolve('out')
CrossSpecies.check(out, [query: 'mouse', sha256: a])
CrossSpecies.check(out, [query: 'mouse', sha256: a])
try {
    CrossSpecies.check(out, [query: 'human', sha256: a])
    assert false: 'Query collision accepted'
} catch (IllegalStateException expected) { }
def old = root.resolve('old')
java.nio.file.Files.createDirectories(old)
old.resolve('result.parquet').toFile().text = 'old'
try {
    CrossSpecies.check(old, [query: 'mouse'])
    assert false: 'Unprovenanced results accepted'
} catch (IllegalStateException expected) { }
println 'PASS: input hashes, repeated inputs, changed query, legacy directory'
