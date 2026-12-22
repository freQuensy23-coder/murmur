package app.murmur.data.models

import app.murmur.core.catalog.Artifact
import app.murmur.core.catalog.CatalogValidator
import app.murmur.core.catalog.FileSpec
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.Outcome
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * On-disk layout (ARCHITECTURE.md 8.3). Models live in noBackupFilesDir (never in backups, never in the APK):
 *   models/<artifactId>/<file.name>            downloaded files (archives extracted in place, then deleted)
 *   models/<artifactId>/<file.name>.part       in-progress download (its length = resume offset)
 *   models/<artifactId>/<file.name>.extracted  stamp: the archive was verified and extracted (it may be deleted)
 *   models/<artifactId>/installed.json         written last, atomically: the artifact is usable iff it exists
 *   models/<artifactId>/prefix-<key>.state     LLM prefix snapshots (ADR-011), deleted with the artifact
 *   models/unit-health.json                    UnitHealth, reset per app version
 *   models/.update/<artifactId>/               new weights of an outdated artifact, same layout (see [staging]);
 *                                              its existence = the user asked for the update
 *   models/.replaced/<artifactId>/             the old weights for the moment of the swap ([swapInStaged])
 * The artifact id contains '@' and '.', both valid in file names; '/' never occurs (CatalogValidator).
 */
class ModelStorage(val root: File) {
    fun dir(id: ArtifactId) = File(root, id.value)
    fun file(id: ArtifactId, name: String) = File(dir(id), name)
    fun part(id: ArtifactId, name: String) = File(dir(id), "$name$PART")
    fun extractedStamp(id: ArtifactId, name: String) = File(dir(id), "$name$EXTRACTED")
    fun marker(id: ArtifactId) = File(dir(id), MARKER)
    fun isInstalled(id: ArtifactId) = marker(id).isFile
    val unitHealthFile: File get() = File(root, UNIT_HEALTH)

    /**
     * Where an update of an installed artifact is downloaded, verified and extracted (the same layout, so the installer
     * runs unchanged on it), while dictation keeps using [dir]. Swapped in by [swapInStaged].
     */
    val staging: ModelStorage by lazy { ModelStorage(File(root, STAGING)) }
    private fun replaced(id: ArtifactId) = File(File(root, REPLACED), id.value)
    /** Catalog file identity the staged files were downloaded for (a newer catalog makes them useless). */
    fun stagedTarget(id: ArtifactId) = File(staging.dir(id), TARGET)
    fun updateRequested(id: ArtifactId) = staging.dir(id).isDirectory

    fun readMarker(id: ArtifactId): InstalledMarker? = try {
        marker(id).takeIf { it.isFile }?.let { json.decodeFromString(InstalledMarker.serializer(), it.readText()) }
    } catch (e: Exception) {
        null   // a torn or foreign file is "not installed"; the next install rewrites it
    }

    fun writeMarker(marker: InstalledMarker) =
        writeAtomically(marker(ArtifactId(marker.artifactId)), json.encodeToString(InstalledMarker.serializer(), marker))

    /** Bytes this artifact's files have on disk right now: finished files, .part lengths, extracted archives. */
    fun bytesDone(a: Artifact): Long = a.files.sumOf { f ->
        when {
            file(a.id, f.name).isFile || extractedStamp(a.id, f.name).isFile -> f.bytes
            else -> part(a.id, f.name).length().coerceAtMost(f.bytes)
        }
    }

    /** Directory the layout paths are relative to: <dir>/<layout["dir"]> for archives that extract into one folder. */
    fun modelDir(a: Artifact): File = a.layout[CatalogValidator.LAYOUT_DIR]?.let { File(dir(a.id), it) } ?: dir(a.id)

    /** Layout roles whose file is missing (empty = complete). */
    fun missingLayout(a: Artifact): List<String> {
        val base = modelDir(a)
        return a.layout.filterKeys { it != CatalogValidator.LAYOUT_DIR }.filter { (_, path) -> !File(base, path).exists() }.keys.toList()
    }

    /** Bytes of the artifact's files (a staged update's [TARGET] stamp is not one of them). */
    fun sizeOnDisk(id: ArtifactId): Long = dir(id).walkBottomUp().filter { it.isFile && it.name != TARGET }.sumOf { it.length() }

    fun totalBytes(): Long = if (root.isDirectory) root.walkBottomUp().filter { it.isFile }.sumOf { it.length() } else 0L

    /** The artifact, its staged update and any half-swapped old weights. */
    fun delete(id: ArtifactId): Boolean {
        val staged = dropStaged(id)
        val old = replaced(id).let { !it.exists() || it.deleteRecursively() }
        return dir(id).deleteRecursively() && staged && old
    }

    fun dropStaged(id: ArtifactId): Boolean = staging.dir(id).let { !it.exists() || it.deleteRecursively() }

    /** Artifact directories present on disk (not the staging areas: their names start with a dot). */
    fun artifactDirs(): List<ArtifactId> =
        root.listFiles()?.filter { it.isDirectory && !it.name.startsWith(".") }?.map { ArtifactId(it.name) }.orEmpty()

    /** Artifacts with a staged update. */
    fun stagedDirs(): List<ArtifactId> = staging.artifactDirs()

    /**
     * Replaces the installed files of [id] by the staged, verified ones (their installed.json is written): the old
     * directory moves aside, the staged one takes its place, the old one is deleted. Two renames on one file system;
     * a process death between them is repaired by [recoverSwaps]. A failed second rename puts the old files back.
     * A loaded engine keeps its open files (POSIX); the next load reads the new ones.
     */
    fun swapInStaged(id: ArtifactId) {
        val live = dir(id)
        val staged = staging.dir(id)
        val old = replaced(id)
        check(staging.isInstalled(id)) { "nothing staged" }
        File(staged, TARGET).delete()
        if (old.exists()) old.deleteRecursively()
        old.parentFile?.mkdirs()
        Files.move(live.toPath(), old.toPath(), StandardCopyOption.ATOMIC_MOVE)
        try {
            Files.move(staged.toPath(), live.toPath(), StandardCopyOption.ATOMIC_MOVE)
        } catch (e: Exception) {
            Files.move(old.toPath(), live.toPath(), StandardCopyOption.ATOMIC_MOVE)
            throw e
        }
        old.deleteRecursively()
    }

    /**
     * Finishes or undoes a swap that a process death interrupted (process start): without a live directory the
     * staged install moves in when it is complete, else the old files go back. Leftover old files are deleted.
     */
    fun recoverSwaps() {
        val ids = File(root, REPLACED).listFiles()?.filter { it.isDirectory }?.map { ArtifactId(it.name) }.orEmpty()
        for (id in ids) {
            val old = replaced(id)
            try {
                if (!dir(id).exists()) {
                    val from = if (staging.isInstalled(id)) staging.dir(id) else old
                    if (from == staging.dir(id)) File(from, TARGET).delete()
                    Files.move(from.toPath(), dir(id).toPath(), StandardCopyOption.ATOMIC_MOVE)
                }
                if (old.exists()) old.deleteRecursively()
            } catch (e: Exception) {
                // Left for the next start; the artifact shows as what the disk says meanwhile.
            }
        }
    }

    companion object {
        const val MARKER = "installed.json"
        const val PART = ".part"
        const val EXTRACTED = ".extracted"
        const val UNIT_HEALTH = "unit-health.json"
        const val STAGING = ".update"
        const val REPLACED = ".replaced"
        const val TARGET = ".target"
        internal val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

        /** tmp file + fsync + atomic rename: readers see the old or the new content, never a torn one. */
        fun writeAtomically(target: File, text: String) {
            target.parentFile?.mkdirs()
            val tmp = File(target.parentFile, ".${target.name}.tmp")
            FileOutputStream(tmp).use { out ->
                out.write(text.encodeToByteArray())
                out.fd.sync()
            }
            Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        }
    }
}

/** Content of installed.json: proves which files were verified, for which catalog version. */
@Serializable
data class InstalledMarker(
    val artifactId: String,
    val catalogVersion: String,
    val files: Map<String, String> = emptyMap(),      // file name -> sha256 verified
    val bytesOnDisk: Long,
    val installedAtMs: Long,
    /** EnginePreparer finished (ARCHITECTURE 8.5); false = a rerun of the job prepares again. */
    val prepared: Boolean = false,
) {
    /**
     * The verified files are the ones [a] lists now: the same names with the same sha256. A marker without a hash for
     * a file (a legacy or foreign one) is not current: which weights it holds is unknown, so an update is offered
     * (the files stay in use until the update is verified).
     */
    fun isCurrent(a: Artifact): Boolean =
        files.keys == a.files.map { it.name }.toSet() &&
            a.files.all { f -> files[f.name]?.takeIf { it.isNotBlank() }?.equals(f.sha256, ignoreCase = true) == true }

    /** The hashes it knows (blank entries of legacy markers dropped). */
    fun knownSha256(): Map<String, String> = files.filterValues { it.isNotBlank() }.mapValues { it.value.lowercase() }
}

/** The catalog identity of [a]'s files ([ModelStorage.stagedTarget]). */
fun fileIdentity(a: Artifact): String = a.files.sortedBy { it.name }.joinToString("\n") { "${it.name}=${it.sha256.lowercase()}" }

/**
 * One file transfer: HTTPS GET with Range resume from the .part length; every redirect target must match
 * CatalogValidator.allowedRedirectHosts; SHA-256 streamed while writing; fsync; atomic rename (WP-13).
 * Returns the final file (the part name without ".part").
 */
interface Downloader {
    suspend fun fetch(url: String, part: File, expectedBytes: Long, expectedSha256: String, onProgress: (Long) -> Unit): Outcome<File>
}

/** tar.bz2 / zip extraction with path-traversal protection (entries must stay inside the artifact dir). WP-13. */
interface ArchiveExtractor {
    fun extract(archive: File, intoDir: File, type: app.murmur.core.catalog.ArchiveType): Outcome<List<File>>
}

/** Bytes needed on disk during install: archive + extracted size (archives double the peak). */
fun peakInstallBytes(a: Artifact): Long = a.files.sumOf { if (it.archive != null) it.bytes * 2 else it.bytes }

/** The GGUF file of an LLM artifact (layout "model", else the first *.gguf). */
fun ggufFile(a: Artifact): FileSpec? =
    a.files.firstOrNull { it.name == a.layout["model"] } ?: a.files.firstOrNull { it.name.endsWith(".gguf") }
