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
def indexes = root.resolve('indexes')
def image = 'docker.io/example/image@sha256:' + ('a' * 64)
def identity = [target_sha256: a, image: image, pr_same_from: 'region-length-scaled']
CrossSpecies.checkIndex(indexes, 'mouse.index', identity)
CrossSpecies.checkIndex(indexes, 'mouse.index', identity)
for (changed in [identity + [target_sha256: 'different'], identity + [pr_same_from: 'old-rule']]) {
    try { CrossSpecies.checkIndex(indexes, 'mouse.index', changed); assert false }
    catch (IllegalStateException expected) { }
}
try { CrossSpecies.checkIndex(indexes, 'tag.index', identity + [image: 'image:latest']); assert false }
catch (IllegalArgumentException expected) { }
java.nio.file.Files.createDirectories(indexes.resolve('legacy.index'))
try { CrossSpecies.checkIndex(indexes, 'legacy.index', identity); assert false }
catch (IllegalStateException expected) { }
println 'PASS: shared index target/rule identity, immutable image and legacy-index rejection'

def exact = root.resolve('exact')
def settings = [extend: false, exact_flags: false, threshold: 0, min_shared_kmers: 2, max_query_pvalue: 1, min_region_score: 0]
CrossSpecies.check(exact, [query: 'mouse', search_settings: settings])
settings.each { key, value ->
    def changed = settings + [(key): value instanceof Boolean ? !value : 20]
    try {
        CrossSpecies.check(exact, [query: 'mouse', search_settings: changed])
        assert false: "Changed search parameter accepted: ${key}"
    } catch (IllegalStateException expected) { }
}
println 'PASS: exact and extended search parameters bind output provenance'

def incomplete = root.resolve('readonly-missing')
try { CrossSpecies.checkIndex(incomplete, 'human.index', identity, true); assert false }
catch (IllegalStateException expected) { }
assert !java.nio.file.Files.exists(incomplete)
def ready = indexes.resolve('mouse.index')
java.nio.file.Files.createDirectories(ready)
ready.resolve('CURRENT').toFile().text = 'MANIFEST-1'
ready.resolve('timing.jsonl').toFile().text = '{}'
CrossSpecies.checkIndex(indexes, 'mouse.index', identity, true)
println 'PASS: read-only consumers reject missing indexes without creating directories'
