import groovy.json.JsonOutput
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest

/** Bind cross-species output directories to their input files before storeDir runs. */
class CrossSpecies {
    static String sha256(Path path) {
        def md = MessageDigest.getInstance('SHA-256')
        path.toFile().withInputStream { stream ->
            byte[] buffer = new byte[65536]
            int n
            while ((n = stream.read(buffer)) > 0) md.update(buffer, 0, n)
        }
        md.digest().encodeHex().toString()
    }

    static void publish(Path manifest, String text) {
        def temp = Files.createTempFile(manifest.parent, '.manifest-', '.tmp')
        try {
            Files.write(temp, text.getBytes('UTF-8'))
            try {
                Files.createLink(manifest, temp)
            } catch (java.nio.file.FileAlreadyExistsException ignored) {
                if (manifest.toFile().text != text)
                    throw new IllegalStateException('Conflicting cache provenance')
            }
        } finally {
            Files.deleteIfExists(temp)
        }
    }

    static void checkIndex(Path root, String name, Map identity, boolean readOnly = false) {
        if (!(identity.image ==~ /.*@sha256:[a-f0-9]{64}/))
            throw new IllegalArgumentException('Cross-species indexes require an immutable container digest')
        if (readOnly && (!Files.isDirectory(root.resolve(name)) ||
                !Files.isRegularFile(root.resolve(name).resolve('CURRENT')) ||
                !Files.isRegularFile(root.resolve(name).resolve('timing.jsonl'))))
            throw new IllegalStateException('Shared index is not complete; its producer must finish first')
        if (!readOnly) Files.createDirectories(root)
        def manifest = root.resolve(name + '.inputs.json')
        def text = JsonOutput.prettyPrint(JsonOutput.toJson(identity)) + '\n'
        if (Files.exists(manifest)) {
            if (manifest.toFile().text != text)
                throw new IllegalStateException('Shared index inputs changed; use a new index cache')
            return
        }
        if (readOnly) throw new IllegalStateException('Shared index has no provenance')
        if (Files.exists(root.resolve(name)))
            throw new IllegalStateException('Shared index has no input provenance; use a new index cache')
        publish(manifest, text)
    }

    static void check(Path directory, Map identity) {
        Files.createDirectories(directory)
        def manifest = directory.resolve('cross-species-inputs.json')
        def text = JsonOutput.prettyPrint(JsonOutput.toJson(identity)) + '\n'
        if (Files.exists(manifest)) {
            if (manifest.toFile().text != text)
                throw new IllegalStateException('Cross-species inputs changed; use a new output directory')
            return
        }
        if (directory.toFile().listFiles().any { it.name != 'cross-species-inputs.json' && !it.name.startsWith('.manifest-') })
            throw new IllegalStateException('Nonempty output directory lacks cross-species provenance')
        publish(manifest, text)
    }
}
