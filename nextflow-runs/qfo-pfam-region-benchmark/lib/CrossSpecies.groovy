import groovy.json.JsonOutput
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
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

    static void check(Path directory, Map identity) {
        Files.createDirectories(directory)
        def manifest = directory.resolve('cross-species-inputs.json')
        def text = JsonOutput.prettyPrint(JsonOutput.toJson(identity)) + '\n'
        if (Files.exists(manifest)) {
            if (manifest.toFile().text != text)
                throw new IllegalStateException('Cross-species inputs changed; use a new output directory')
            return
        }
        if (directory.toFile().listFiles().any { it.name != 'cross-species-inputs.json' })
            throw new IllegalStateException('Nonempty output directory lacks cross-species provenance')
        try {
            Files.write(manifest, text.getBytes('UTF-8'), StandardOpenOption.CREATE_NEW)
        } catch (java.nio.file.FileAlreadyExistsException ignored) {
            check(directory, identity)
        }
    }
}
