import groovy.json.JsonOutput
import groovy.json.JsonSlurper
import java.nio.file.Path
import java.security.MessageDigest

/** Keep fitted indexes and cached searches tied to their settings and image reference. */
class FitCache {
    /** Refuse legacy or different-rule searches before storeDir can return them. */
    static void checkRule(Path directory, String rule) {
        def manifest = directory.resolve('pr-same-rule.txt')
        if (java.nio.file.Files.exists(manifest)) {
            if (manifest.toFile().text != rule) {
                throw new IllegalStateException('Cached searches use a different Pr(same) rule; use a new --outdir.')
            }
            return
        }
        // Legacy runs retain their paths and behavior; a nonempty rule requires provenance.
        if (!rule) return
        def existing = directory.toFile().listFiles()
        if (existing?.any { it.name.endsWith('.regions.parquet') }) {
            throw new IllegalStateException('Cached searches have no Pr(same) provenance; use a new --outdir.')
        }
        java.nio.file.Files.createDirectories(directory)
        try {
            java.nio.file.Files.write(manifest, rule.getBytes('UTF-8'),
                java.nio.file.StandardOpenOption.CREATE_NEW)
        } catch (java.nio.file.FileAlreadyExistsException ignored) {
            checkRule(directory, rule)
        }
    }

    static String ruleDirectory(String root, String rule) {
        if (!rule) return root
        def digest = MessageDigest.getInstance('SHA-256')
            .digest(rule.getBytes('UTF-8')).encodeHex().toString()
        return "${root}/pr-same-${digest}"
    }

    static String indexSuffix(String penalty, String xdrop, int queries, String image) {
        if (!penalty) return ''
        def digest = MessageDigest.getInstance('SHA-256')
            .digest(image.getBytes('UTF-8')).encodeHex().toString()
        return ".ka-c${penalty}.x${xdrop}.q${queries}.i${digest}"
    }

    static Map searchSettings(String indexName, threshold, minShared, maxPvalue, minScore) {
        return [index: indexName, threshold: threshold.toString(),
                min_shared_kmers: minShared.toString(),
                max_query_pvalue: maxPvalue.toString(), min_region_score: minScore.toString()]
    }

    static void checkSearch(Path directory, String stem, Map settings) {
        if (!directory.resolve(stem + '.regions.parquet').toFile().exists()) return
        def manifest = directory.resolve(stem + '.search-settings.json').toFile()
        if (!manifest.exists() || new JsonSlurper().parse(manifest) != settings) {
            throw new IllegalStateException(
                "Cached extended search ${stem} has missing or different settings. " +
                'Use a new --outdir; preserve the old results as evidence.')
        }
    }

    /** A run with no extension must not reuse a result that an extended run stored. */
    static void checkUnextendedSearch(Path directory, String stem) {
        if (!directory.resolve(stem + '.regions.parquet').toFile().exists()) return
        if (directory.resolve(stem + '.search-settings.json').toFile().exists()) {
            throw new IllegalStateException(
                "Cached search ${stem} was stored by a run with extension, and this run " +
                'searches it without extension. Use a new --outdir; preserve the old ' +
                'results as evidence.')
        }
    }

    static String json(Map settings) {
        return JsonOutput.toJson(settings)
    }
}
