package app.murmur.data.models

import app.murmur.core.catalog.Artifact
import app.murmur.core.catalog.Catalog
import app.murmur.core.dictation.EnginePreparer
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.MurmurError
import app.murmur.core.model.Outcome
import app.murmur.core.store.InstallState
import app.murmur.core.store.ModelUpdate
import java.io.IOException
import kotlinx.coroutines.CancellationException

/**
 * Everything one download job does for one artifact (ARCHITECTURE 8.5), without Android types so that it runs in JVM
 * tests: free-space check, every file through the [Downloader] (resume, verify, rename), Verifying, extraction of
 * archives (then the archive is deleted), the layout check, installed.json, Preparing through the [EnginePreparer]
 * (a report's needsCpuArtifact is queued), Installed. Re-running it after a process death continues where the disk
 * says it stopped: finished files are kept, parts resume, an extracted archive is not fetched again, an installed
 * but unprepared artifact is only prepared.
 *
 * Errors set the state themselves and are results, never exceptions (the job runs in :main, next to dictation):
 * NoNetwork -> Paused (the job retries); out of space (ENOSPC, or a disk error while free space is under the
 * pre-check rule) -> Paused(LowStorage); any other disk error (installed.json, the stamp, a rename) ->
 * Failed(StorageFailed); anything else -> Failed. Cancellation (pause, onStopJob) propagates; the caller sets the
 * paused state.
 */
class ArtifactInstaller(
    private val storage: ModelStorage,
    private val downloader: Downloader,
    private val extractor: ArchiveExtractor,
    private val states: InstallStateStore,
    private val preparer: () -> EnginePreparer?,
    private val queue: suspend (ArtifactId) -> Unit,
    private val freeBytes: () -> Long,
    private val now: () -> Long = System::currentTimeMillis,
    private val log: DlLog = DlLog.NONE,
    /** Bytes received over the network in this run (JobService.updateTransferredNetworkBytes). */
    private val onTransferred: (Long) -> Unit = {},
) {
    suspend fun install(catalog: Catalog, id: ArtifactId): Outcome<InstallState.Installed> {
        val artifact = catalog.artifact(id)?.second
            ?: return fail(states::setProgress, id, MurmurError.CatalogInvalid("unknown artifact"))
        var into = storage
        return try {
            installOrErr(catalog, artifact) { into = it }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            // A disk error outside the downloader: installed.json, the .extracted stamp, a directory that vanished, the swap.
            log.event("install_exception", "artifact" to id.value, "err" to e.javaClass.simpleName, "noSpace" to isNoSpace(e))
            val r = diskFailure(artifact, into, if (e is IOException) diskError(e, "install") else MurmurError.Internal("install: ${e.javaClass.simpleName}"))
            if (into !== storage && r.error != MurmurError.LowStorage) storage.dropStaged(id)
            r
        }
    }

    private suspend fun installOrErr(catalog: Catalog, artifact: Artifact, using: (ModelStorage) -> Unit): Outcome<InstallState.Installed> {
        val id = artifact.id
        val marker = storage.readMarker(id)
        var updated = false
        if (marker == null) {
            if (storage.updateRequested(id)) storage.dropStaged(id)   // nothing installed to update
            val r = fetchAndUnpack(catalog, artifact, storage)
            if (r is Outcome.Err) return r
        } else if (!marker.isCurrent(artifact) && storage.updateRequested(id)) {
            using(storage.staging)
            val r = update(catalog, artifact, marker)
            using(storage)
            if (r is Outcome.Err) return r
            updated = true
        } else if (storage.updateRequested(id)) {
            log.event("update_not_needed", "artifact" to id.value, "current" to marker.isCurrent(artifact))
            storage.dropStaged(id)
        }
        val current = storage.readMarker(id) ?: return fail(states::setProgress, id, MurmurError.StorageFailed("marker unreadable"))
        if (!current.prepared) {
            // The new files are in place and verified: they serve dictation while they are prepared.
            if (updated) states.set(id, states.installed(current, artifact).copy(update = ModelUpdate(artifact.downloadBytes, InstallState.Verifying)))
            prepare(artifact, current)
        }
        val installed = states.installed(storage.readMarker(id) ?: current, artifact)
        states.set(id, installed)
        log.event("install_done", "artifact" to id.value, "bytes" to current.bytesOnDisk, "updated" to updated)
        return Outcome.Ok(installed)
    }

    /**
     * Fetches the catalog's files of an installed, outdated artifact into the staging area and swaps them in. The
     * installed files keep serving dictation until the swap. Staged files of an older catalog are dropped first.
     */
    private suspend fun update(catalog: Catalog, a: Artifact, old: InstalledMarker): Outcome<Unit> {
        val id = a.id
        val staging = storage.staging
        // Normally set by enqueue or the disk; the progress itself follows from the first download step.
        if ((states.get(id) as? InstallState.Installed)?.update == null) states.set(id, states.installed(old, a, InstallState.Verifying))
        val target = fileIdentity(a)
        val stamp = storage.stagedTarget(id)
        if (stamp.isFile && stamp.readText() != target) {
            log.event("update_stale_staging", "artifact" to id.value)
            storage.dropStaged(id)
        }
        staging.dir(id).mkdirs()
        if (!stamp.isFile) ModelStorage.writeAtomically(stamp, target)
        log.event("update_start", "artifact" to id.value, "from" to old.catalogVersion, "to" to catalog.catalogVersion)
        val r = fetchAndUnpack(catalog, a, staging)
        if (r is Outcome.Err) {
            // Resumable (network, server, disk full): the parts and the request stay for the next run or the job's
            // retry. A bad file or layout: the staged files are useless.
            val keep = r.error == MurmurError.NoNetwork || r.error == MurmurError.LowStorage ||
                r.error is MurmurError.DownloadFailed || r.error is MurmurError.Timeout
            if (!keep) storage.dropStaged(id)
            log.event("update_failed", "artifact" to id.value, "code" to r.error.code, "keptParts" to keep)
            return r
        }
        storage.swapInStaged(id)
        log.event("update_swapped", "artifact" to id.value, "bytes" to storage.readMarker(id)?.bytesOnDisk)
        return Outcome.Ok(Unit)
    }

    /**
     * Downloads, verifies and extracts [a] into [into] (the artifact directory, or the staging area of an update)
     * and writes its installed.json there. States go through [InstallStateStore.setProgress]: while updating they
     * are the update's progress, the artifact stays Installed.
     */
    private suspend fun fetchAndUnpack(catalog: Catalog, a: Artifact, into: ModelStorage): Outcome<Unit> {
        val id = a.id
        val total = a.downloadBytes
        val set: (ArtifactId, InstallState) -> Unit = states::setProgress
        into.dir(id).mkdirs()
        dropExtractedArchives(a, into)
        val done0 = into.bytesDone(a)
        val needed = peakInstallBytes(a) - done0 + RESERVE_BYTES
        val free = freeBytes()
        if (free < needed) {
            log.event("install_low_storage", "artifact" to id.value, "needed" to needed, "free" to free)
            set(id, InstallState.Paused(done0, total, MurmurError.LowStorage))
            return Outcome.Err(MurmurError.LowStorage)
        }
        val meter = Meter(now)
        var before = 0L
        var transferred = 0L   // network bytes of this run, all files
        var lastEmit = 0L
        var lastTransferReport = 0L
        for (f in a.files) {
            if (into.file(id, f.name).isFile || into.extractedStamp(id, f.name).isFile) { before += f.bytes; continue }
            val base = before
            var fileStart = -1L   // the downloader reports the resume offset first
            var fileLatest = 0L
            val r = downloader.fetch(f.url, into.part(id, f.name), f.bytes, f.sha256) { onFile ->
                val done = base + onFile
                if (fileStart < 0) fileStart = onFile
                fileLatest = onFile
                val t = now()
                // A binder call on Android: about once a second, not once per buffer.
                if (t - lastTransferReport >= TRANSFER_EVERY_MS || onFile == f.bytes) {
                    lastTransferReport = t
                    onTransferred(transferred + (onFile - fileStart))
                }
                meter.add(t, done)
                if (t - lastEmit >= EMIT_EVERY_MS || onFile == f.bytes) {
                    lastEmit = t
                    set(id, InstallState.Downloading(done, total, meter.bytesPerSec()))
                }
            }
            if (r is Outcome.Err) {
                log.event("install_file_failed", "artifact" to id.value, "file" to f.name, "code" to r.error.code)
                return when (r.error) {
                    MurmurError.NoNetwork -> {
                        set(id, InstallState.Paused(into.bytesDone(a), total, MurmurError.NoNetwork))
                        Outcome.Err(MurmurError.NoNetwork)
                    }
                    MurmurError.LowStorage, is MurmurError.StorageFailed -> diskFailure(a, into, r.error)
                    else -> {
                        set(id, InstallState.Failed(r.error))
                        Outcome.Err(r.error)
                    }
                }
            }
            if (fileStart >= 0) transferred += fileLatest - fileStart
            before += f.bytes
        }
        set(id, InstallState.Verifying)
        for (f in a.files) {
            val stamped = into.extractedStamp(id, f.name).isFile
            val file = into.file(id, f.name)
            if (!stamped && (!file.isFile || file.length() != f.bytes)) {
                file.delete()
                return fail(set, id, MurmurError.ChecksumMismatch)
            }
        }
        val archives = a.files.filter { it.archive != null && !into.extractedStamp(id, it.name).isFile }
        if (archives.isNotEmpty()) set(id, InstallState.Extracting)
        for (f in archives) {
            val archive = into.file(id, f.name)
            when (val r = extractor.extract(archive, into.dir(id), f.archive!!)) {
                is Outcome.Err -> {
                    val e = r.error
                    if (e == MurmurError.LowStorage || (e is MurmurError.StorageFailed && outOfSpace(a, into))) {
                        return diskFailure(a, into, MurmurError.LowStorage)   // the verified archive stays: extract again later
                    }
                    archive.delete()
                    return fail(set, id, e)
                }
                is Outcome.Ok -> {
                    ModelStorage.writeAtomically(into.extractedStamp(id, f.name), f.sha256)
                    archive.delete()
                }
            }
        }
        val missing = into.missingLayout(a)
        if (missing.isNotEmpty()) {
            log.event("install_layout_missing", "artifact" to id.value, "roles" to missing.joinToString(","))
            return fail(set, id, MurmurError.CatalogInvalid("layout missing: ${missing.joinToString(",")}"))
        }
        into.writeMarker(
            InstalledMarker(
                artifactId = id.value,
                catalogVersion = catalog.catalogVersion,
                files = a.files.associate { it.name to it.sha256 },
                bytesOnDisk = into.sizeOnDisk(id),
                installedAtMs = now(),
            ),
        )
        return Outcome.Ok(Unit)
    }

    /**
     * An archive whose .extracted stamp exists was extracted completely; it is still on disk only when the process
     * died between the stamp and the delete. It is never needed again.
     */
    private fun dropExtractedArchives(a: Artifact, into: ModelStorage) {
        for (f in a.files) {
            if (f.archive == null || !into.extractedStamp(a.id, f.name).isFile) continue
            val archive = into.file(a.id, f.name)
            if (archive.isFile) {
                log.event("install_drop_extracted_archive", "artifact" to a.id.value, "file" to f.name, "bytes" to archive.length())
                archive.delete()
            }
        }
    }

    /** The same rule as the pre-check: less free space than the rest of the install plus the reserve. */
    private fun outOfSpace(a: Artifact, into: ModelStorage): Boolean =
        freeBytes() < peakInstallBytes(a) - into.bytesDone(a) + RESERVE_BYTES

    /** A disk error: Paused(LowStorage) when the disk is full (the user frees space and resumes), else Failed. */
    private fun diskFailure(a: Artifact, into: ModelStorage, error: MurmurError): Outcome.Err {
        if (error == MurmurError.LowStorage || (error is MurmurError.StorageFailed && outOfSpace(a, into))) {
            log.event("install_low_storage", "artifact" to a.id.value, "during" to "install", "code" to error.code)
            states.setProgress(a.id, InstallState.Paused(into.bytesDone(a), a.downloadBytes, MurmurError.LowStorage))
            return Outcome.Err(MurmurError.LowStorage)
        }
        return fail(states::setProgress, a.id, error)
    }

    private suspend fun prepare(a: Artifact, marker: InstalledMarker) {
        val p = preparer() ?: return
        states.setProgress(a.id, InstallState.Preparing(0f))
        val r = try {
            p.prepareArtifact(a.id) { states.setProgress(a.id, InstallState.Preparing(it.coerceIn(0f, 1f))) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Outcome.Err(MurmurError.Internal("prepare: ${e.javaClass.simpleName}"))
        }
        when (r) {
            is Outcome.Ok -> {
                val report = r.value
                log.event(
                    "prepare_done", "artifact" to a.id.value, "proven" to report.proven.joinToString(","),
                    "failed" to report.failed.entries.joinToString(",") { "${it.key}:${it.value.code}" },
                    "untested" to report.untested.entries.joinToString(",") { "${it.key}:${it.value.code}" },
                    "needsCpu" to report.needsCpuArtifact?.value,
                )
                report.needsCpuArtifact?.let { cpu -> if (!storage.isInstalled(cpu)) queue(cpu) }
                storage.writeMarker(marker.copy(prepared = true))
            }
            // The artifact stays installed; unit health learns from the first real load (ARCHITECTURE 4.4).
            is Outcome.Err -> log.event("prepare_failed", "artifact" to a.id.value, "code" to r.error.code)
        }
    }

    private fun fail(set: (ArtifactId, InstallState) -> Unit, id: ArtifactId, error: MurmurError): Outcome.Err {
        log.event("install_failed", "artifact" to id.value, "code" to error.code)
        set(id, InstallState.Failed(error))
        return Outcome.Err(error)
    }

    /** Download speed over the last few seconds. */
    private class Meter(private val now: () -> Long) {
        private val samples = ArrayDeque<Pair<Long, Long>>()
        fun add(t: Long, bytes: Long) {
            samples.addLast(t to bytes)
            while (samples.size > 2 && t - samples.first().first > WINDOW_MS) samples.removeFirst()
        }
        fun bytesPerSec(): Long {
            if (samples.size < 2) return 0
            val (t0, b0) = samples.first()
            val (t1, b1) = samples.last()
            return if (t1 > t0) (b1 - b0) * 1000 / (t1 - t0) else 0
        }
    }

    companion object {
        /** Free space kept on top of the peak install bytes (ARCHITECTURE 8.5). */
        const val RESERVE_BYTES = 200L * 1024 * 1024
        private const val EMIT_EVERY_MS = 250L
        private const val TRANSFER_EVERY_MS = 1_000L
        private const val WINDOW_MS = 3_000L
    }
}
