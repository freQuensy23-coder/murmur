package app.murmur.data.models

import app.murmur.core.catalog.ArchiveType
import app.murmur.core.catalog.Artifact
import app.murmur.core.catalog.Catalog
import app.murmur.core.catalog.CatalogRepository
import app.murmur.core.catalog.FileSpec
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.MurmurError
import app.murmur.core.model.Outcome
import app.murmur.core.store.InstallState
import java.io.ByteArrayOutputStream
import java.io.File
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.apache.commons.compress.archivers.tar.TarArchiveEntry
import org.apache.commons.compress.archivers.tar.TarArchiveOutputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Catalog weights that change under an installed artifact (same id, same byte size, other sha256: v0.2.3 -> v0.2.4):
 * the install is detected as outdated but stays Installed and in use, the user's update is staged, verified and
 * swapped in, and a failed or cancelled update leaves the installed files alone.
 */
class ModelUpdateTest {
    @get:org.junit.Rule val timeout: org.junit.rules.Timeout = org.junit.rules.Timeout.seconds(60)

    private class Catalogs(initial: Catalog) : CatalogRepository {
        val flow = MutableStateFlow(initial)
        override val catalog: StateFlow<Catalog> = flow
        override suspend fun addCustom(entry: app.murmur.core.catalog.ModelEntry) = Unit
        override suspend fun removeCustom(id: app.murmur.core.model.ModelId) = Unit
    }

    private val net = FakeTransport()
    private val storage = ModelStorage(tempDir("models"))
    private val preparer = RecordingPreparer().also { it.storage = storage }
    private val scheduler = FakeScheduler()
    private var free = 50L shl 30

    // v1 and v2 of a two-file artifact: the weights change (same size), the tokens do not.
    private val modelV1 = bytesOf(300_000, 1)
    private val modelV2 = bytesOf(300_000, 2)
    private val tokens = "a 0\nb 1\n".encodeToByteArray()
    private val tokensSpec = hfSpec("tokens.txt", tokens)
    private fun plain(model: ByteArray) =
        testArtifact("plain@onnx", hfSpec("model.onnx", model), tokensSpec, layout = mapOf("model" to "model.onnx", "tokens" to "tokens.txt"))
    private val plainV1 = plain(modelV1)
    private val plainV2 = plain(modelV2)

    // An archive artifact (QNN-style folder) whose packed encoder changes.
    private val encV1 = bytesOf(120_000, 7)
    private val encV2 = bytesOf(120_000, 8)
    private val tarV1 = tar("pkg/encoder.bin" to encV1, "pkg/tokens.txt" to tokens)
    private val tarV2 = tar("pkg/encoder.bin" to encV2, "pkg/tokens.txt" to tokens)
    private fun archived(t: ByteArray) =
        testArtifact("archived@qnn", hfSpec("pkg.tar.bz2", t, ArchiveType.TAR_BZ2), layout = mapOf("dir" to "pkg", "encoder" to "encoder.bin", "tokens" to "tokens.txt"))

    private val catalogs = Catalogs(catalogWith(plainV1, archived(tarV1)))
    private fun downloads() = ModelDownloads(storage, catalogs, scheduler, net, { preparer }, { free })

    private fun serve(vararg pairs: Pair<FileSpec, ByteArray>) { for ((f, b) in pairs) net.files[f.url] = b }

    private fun tar(vararg files: Pair<String, ByteArray>): ByteArray {
        val out = ByteArrayOutputStream()
        TarArchiveOutputStream(BZip2CompressorOutputStream(out)).use { t ->
            for ((n, d) in files) { t.putArchiveEntry(TarArchiveEntry(n).apply { size = d.size.toLong() }); t.write(d); t.closeArchiveEntry() }
        }
        return out.toByteArray()
    }

    /** Installs [a] as the current catalog has it, then moves the catalog to [next] (an app update). */
    private fun installThenCatalog(a: Artifact, content: Pair<FileSpec, ByteArray>, next: Catalog): ModelDownloads {
        serve(content, tokensSpec to tokens)
        val d = downloads()
        assertEquals(Outcome.Ok(Unit), d.enqueue(a.id, wifiOnly = true))
        assertTrue(runBlocking { d.runJob(a.id, wifiOnly = true) } is Outcome.Ok)
        scheduler.scheduled.clear()
        catalogs.flow.value = next
        return downloads()   // process start with the new catalog
    }

    private fun installed(d: ModelDownloads, id: ArtifactId) = d.states.get(id) as? InstallState.Installed ?: error("not installed: ${d.states.get(id)}")
    private fun leftovers(id: ArtifactId) = listOf(File(storage.root, ".update/${id.value}"), File(storage.root, ".replaced/${id.value}")).filter { it.exists() }

    @Test
    fun changedShaWithTheSameIdAndSizeIsOutdatedStillInstalledAndUpdatesOnlyOnRequest() = runBlocking {
        assertEquals(plainV1.id, plainV2.id)
        assertEquals(plainV1.downloadBytes, plainV2.downloadBytes)
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))

        val before = installed(d, plainV1.id)
        assertNotNull("outdated is detected", before.update)
        assertEquals(plainV2.downloadBytes, before.update!!.downloadBytes)
        assertNull(before.update!!.progress)
        assertEquals("the hash of the file really installed", sha256(modelV1), before.sha256["model.onnx"])

        // A plain download (onboarding, the hub's Download) never pulls the new weights silently.
        assertEquals(Outcome.Ok(Unit), d.enqueue(plainV1.id, wifiOnly = true))
        assertTrue(scheduler.scheduled.isEmpty())

        // The user's update: queued with the download policy, the old files stay Installed meanwhile.
        serve(plainV2.files[0] to modelV2)
        preparer.prepared.clear()
        assertEquals(Outcome.Ok(Unit), d.enqueue(plainV1.id, wifiOnly = true, update = true))
        assertEquals(true, scheduler.scheduled[plainV1.id])
        assertEquals(InstallState.Queued(true), installed(d, plainV1.id).update!!.progress)

        val r = d.runJob(plainV1.id, wifiOnly = true)
        assertTrue(r.toString(), r is Outcome.Ok)
        val after = installed(d, plainV1.id)
        assertNull(after.update)
        assertEquals(sha256(modelV2), after.sha256["model.onnx"])
        assertArrayEquals(modelV2, storage.file(plainV1.id, "model.onnx").readBytes())
        assertArrayEquals(tokens, storage.file(plainV1.id, "tokens.txt").readBytes())
        assertEquals(mapOf("model.onnx" to sha256(modelV2), "tokens.txt" to sha256(tokens)), storage.readMarker(plainV1.id)!!.files)
        assertEquals("prepared again for the new weights", listOf(plainV1.id), preparer.prepared)
        assertTrue(storage.readMarker(plainV1.id)!!.prepared)
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
        assertEquals(setOf(plainV1.id), storage.artifactDirs().toSet())
    }

    @Test
    fun unchangedShaIsUpToDateAndAnUpdateRequestIsANoOp() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV1, archived(tarV1)))
        val st = installed(d, plainV1.id)
        assertNull(st.update)
        assertEquals(mapOf("model.onnx" to sha256(modelV1), "tokens.txt" to sha256(tokens)), st.sha256)
        assertEquals(Outcome.Ok(Unit), d.enqueue(plainV1.id, wifiOnly = true, update = true))
        assertTrue(scheduler.scheduled.isEmpty())
        assertFalse(storage.updateRequested(plainV1.id))
    }

    @Test
    fun aDamagedUpdateKeepsTheOldModelAndDeletesTheStagedFiles() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        serve(plainV2.files[0] to bytesOf(300_000, 99))   // not what the catalog's sha256 says
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        val r = d.runJob(plainV1.id, wifiOnly = true)
        assertEquals(Outcome.Err(MurmurError.ChecksumMismatch), r)
        val st = installed(d, plainV1.id)
        assertEquals(InstallState.Failed(MurmurError.ChecksumMismatch), st.update!!.progress)
        assertArrayEquals("dictation keeps the old weights", modelV1, storage.file(plainV1.id, "model.onnx").readBytes())
        assertEquals(sha256(modelV1), storage.readMarker(plainV1.id)!!.files["model.onnx"])
        assertEquals(sha256(modelV1), st.sha256["model.onnx"])
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
    }

    @Test
    fun anUpdateWithoutNetworkKeepsTheOldModelAndItsPartsUntilCancelled() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        serve(plainV2.files[0] to modelV2)
        net.dropAfter = 100_000
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        val r = d.runJob(plainV1.id, wifiOnly = true)
        assertEquals(Outcome.Err(MurmurError.NoNetwork), r)
        val st = installed(d, plainV1.id)
        assertTrue(st.update!!.progress is InstallState.Paused)
        assertArrayEquals(modelV1, storage.file(plainV1.id, "model.onnx").readBytes())
        assertTrue("parts kept for the resume", storage.staging.bytesDone(plainV2) > 0)
        // After a process death (the job is gone) the staged update shows as paused, the artifact as installed.
        scheduler.scheduled.clear()
        val restarted = downloads()
        val again = installed(restarted, plainV1.id)
        assertTrue(again.update!!.progress is InstallState.Paused)
        restarted.cancelUpdate(plainV1.id)
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
        assertNull(installed(restarted, plainV1.id).update!!.progress)
        assertArrayEquals(modelV1, storage.file(plainV1.id, "model.onnx").readBytes())
    }

    @Test
    fun aServerErrorKeepsTheUpdateRequestSoTheJobRetryFinishesIt() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        serve(plainV2.files[0] to modelV2)
        net.status = 503   // retried by the job (ModelDownloadJob.wantsRetry)
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        val r = d.runJob(plainV1.id, wifiOnly = true)
        assertTrue(r.toString(), r is Outcome.Err && r.error is MurmurError.DownloadFailed)
        assertTrue("the request survives for the retry", storage.updateRequested(plainV1.id))
        assertArrayEquals(modelV1, storage.file(plainV1.id, "model.onnx").readBytes())
        assertNotNull(installed(d, plainV1.id).update)
        net.status = null
        assertTrue(d.runJob(plainV1.id, wifiOnly = true) is Outcome.Ok)
        assertNull(installed(d, plainV1.id).update)
        assertArrayEquals(modelV2, storage.file(plainV1.id, "model.onnx").readBytes())
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
    }

    @Test
    fun aUserPauseOfAnUpdateLeavesTheArtifactInstalled() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        d.pause(plainV1.id)
        val st = installed(d, plainV1.id)
        assertEquals(MurmurError.DownloadPaused, (st.update!!.progress as InstallState.Paused).reason)
        d.onStopped(plainV1.id, StopKind.NETWORK, wifiOnly = true)
        assertEquals(MurmurError.NoNetwork, (installed(d, plainV1.id).update!!.progress as InstallState.Paused).reason)
    }

    @Test
    fun aLegacyMarkerWithoutHashesIsOutdatedAndReportsNoCatalogHash() = runBlocking {
        val d0 = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV1, archived(tarV1)))
        val m = storage.readMarker(plainV1.id)!!
        // An installed.json without the files map (or with blank hashes) says nothing about which weights are there.
        storage.marker(plainV1.id).writeText("""{"artifactId":"${m.artifactId}","catalogVersion":"old","bytesOnDisk":${m.bytesOnDisk},"installedAtMs":7,"prepared":true}""")
        assertNotNull(storage.readMarker(plainV1.id))
        val d = downloads()
        val st = installed(d, plainV1.id)
        assertNotNull(st.update)
        assertTrue(st.sha256.isEmpty())
        assertEquals("unverified-7-${m.bytesOnDisk}", DefaultModelResolver.installedSha(st, plainV1.files[0]))
        assertNotEquals(DefaultModelResolver.contentId(installed(d0, plainV1.id)), DefaultModelResolver.contentId(st))
        // Blank entries are the same as missing ones.
        storage.writeMarker(m.copy(files = mapOf("model.onnx" to "", "tokens.txt" to sha256(tokens))))
        assertNotNull(installed(downloads(), plainV1.id).update)
        // The update brings it back to a known state.
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        assertTrue(d.runJob(plainV1.id, wifiOnly = true) is Outcome.Ok)
        val after = installed(d, plainV1.id)
        assertNull(after.update)
        assertEquals(sha256(modelV1), after.sha256["model.onnx"])
    }

    @Test
    fun aMultiFileArchiveArtifactIsSwappedAsAWhole() = runBlocking {
        val v1 = archived(tarV1)
        val v2 = archived(tarV2)
        serve(v1.files[0] to tarV1)
        val d0 = downloads()
        d0.enqueue(v1.id, wifiOnly = true)
        assertTrue(d0.runJob(v1.id, wifiOnly = true) is Outcome.Ok)
        // A prefix snapshot of the old weights must not survive them.
        File(storage.dir(v1.id), "prefix-abc.state").writeText("old")
        catalogs.flow.value = catalogWith(plainV1, v2)
        val d = downloads()
        assertNotNull(installed(d, v1.id).update)
        assertArrayEquals(encV1, File(storage.modelDir(v1), "encoder.bin").readBytes())
        serve(v2.files[0] to tarV2)
        d.enqueue(v1.id, wifiOnly = true, update = true)
        val r = d.runJob(v1.id, wifiOnly = true)
        assertTrue(r.toString(), r is Outcome.Ok)
        assertNull(installed(d, v1.id).update)
        assertArrayEquals(encV2, File(storage.modelDir(v2), "encoder.bin").readBytes())
        assertArrayEquals(tokens, File(storage.modelDir(v2), "tokens.txt").readBytes())
        assertFalse(File(storage.dir(v1.id), "prefix-abc.state").exists())
        assertFalse("the archive is deleted after extraction", storage.file(v1.id, "pkg.tar.bz2").exists())
        assertFalse(File(storage.dir(v1.id), ModelStorage.TARGET).exists())
        assertEquals(emptyList<File>(), leftovers(v1.id))
    }

    @Test
    fun aSwapInterruptedByAProcessDeathIsFinishedOrUndoneAtStart() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        // Half-swapped, staged install complete: the new files move in.
        val staged = storage.staging
        staged.dir(plainV1.id).mkdirs()
        staged.file(plainV1.id, "model.onnx").writeBytes(modelV2)
        staged.file(plainV1.id, "tokens.txt").writeBytes(tokens)
        staged.writeMarker(storage.readMarker(plainV1.id)!!.copy(files = mapOf("model.onnx" to sha256(modelV2), "tokens.txt" to sha256(tokens))))
        val replaced = File(storage.root, ".replaced/${plainV1.id.value}")
        replaced.parentFile.mkdirs()
        assertTrue(storage.dir(plainV1.id).renameTo(replaced))
        val after = downloads()
        assertNull(installed(after, plainV1.id).update)
        assertArrayEquals(modelV2, storage.file(plainV1.id, "model.onnx").readBytes())
        assertEquals(emptyList<File>(), leftovers(plainV1.id))

        // Half-swapped with nothing complete staged: the old files go back.
        assertTrue(storage.dir(plainV1.id).renameTo(replaced))
        val back = downloads()
        assertNotNull(installed(back, plainV1.id))
        assertArrayEquals(modelV2, storage.file(plainV1.id, "model.onnx").readBytes())
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
    }

    @Test
    fun aDeleteRemovesTheStagedUpdateToo() = runBlocking {
        val d = installThenCatalog(plainV1, plainV1.files[0] to modelV1, catalogWith(plainV2, archived(tarV1)))
        serve(plainV2.files[0] to modelV2)
        net.dropAfter = 50_000
        d.enqueue(plainV1.id, wifiOnly = true, update = true)
        d.runJob(plainV1.id, wifiOnly = true)
        assertTrue(storage.updateRequested(plainV1.id))
        d.delete(plainV1.id)
        assertEquals(InstallState.NotInstalled, d.states.get(plainV1.id))
        assertEquals(emptyList<File>(), leftovers(plainV1.id))
        assertFalse(storage.dir(plainV1.id).exists())
    }
}
