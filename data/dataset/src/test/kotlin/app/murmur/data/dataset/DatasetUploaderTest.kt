package app.murmur.data.dataset

import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.EntryId
import app.murmur.core.model.ModelId
import app.murmur.core.store.AppRef
import app.murmur.core.store.AudioRef
import app.murmur.core.store.CleanupUse
import app.murmur.core.store.EntryContext
import app.murmur.core.store.EntryStatus
import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.InsertMethod
import app.murmur.core.store.ModelUse
import app.murmur.core.store.Timings
import app.murmur.core.store.UploadState
import app.murmur.core.store.uploadState
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequest
import app.murmur.testing.FakeClock
import app.murmur.testing.InMemoryHistoryRepository
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.time.Instant
import java.time.LocalDate

class DatasetUploaderTest {
    private val history = InMemoryHistoryRepository()
    private val puts = mutableListOf<Pair<String, ByteArray>>()
    private var failOn: ((String) -> Exception?)? = null
    private var creds: Credentials? = Credentials("GKtest", "secret")
    private val audioBytes = byteArrayOf(0x4f, 0x67, 0x67, 0x53, 1, 2, 3)

    private val uploader = DatasetUploader(
        history = history,
        credentials = { creds },
        installId = { "inst-1" },
        appVersion = "1.2.3",
        readAudio = { audioBytes },
        client = { ObjectPut { key, body, _ -> failOn?.invoke(key)?.let { throw it }; puts += key to body; "\"etag\"" } },
        now = { 42L },
    )

    private fun entry(final: String = "Привет, Дима.") = HistoryEntry(
        id = EntryId(0),
        createdAt = Instant.parse("2026-12-09T10:00:00Z"),
        localDay = LocalDate.of(2026, 12, 9),
        app = AppRef("org.telegram.messenger", "Telegram", null),
        status = EntryStatus.INSERTED,
        finalText = final,
        rawText = "привет дима",
        language = "ru",
        asr = ModelUse(ModelId("parakeet"), ArtifactId("parakeet@cpu"), ComputeUnit.CPU),
        cleanup = CleanupUse(ModelUse(ModelId("qwen"), ArtifactId("qwen@cpu"), ComputeUnit.CPU), "default.v4", "accept", null),
        audio = AudioRef("/data/audio/1.ogg", 3000, 7, "opus"),
        timings = Timings(3000, 2500, 900, null, 600, null),
        insertMethod = InsertMethod.COMMIT_TEXT,
        failureCode = null,
        context = EntryContext(buildJsonObject { put("v", 2) }, "<context>\nTerms on screen: Дима\n</context>", listOf("Дима"), "default.v4"),
    )

    private suspend fun marked(final: String = "Привет, Дима."): EntryId {
        val id = history.insert(entry(final))
        history.setDataset(id, true)
        return id
    }

    private fun record(i: Int) = Json.parseToJsonElement(puts[i].second.decodeToString()).jsonObject

    @Test
    fun uploadsAudioFirstThenRecordWithTheEditedTarget() = runTest {
        val id = marked()
        history.setTarget(id, "Привет, Дима!")
        val uuid = history.entry(id).first()!!.uuid!!

        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())

        assertEquals(listOf("v1/inst-1/$uuid/audio.ogg", "v1/inst-1/$uuid/record.json"), puts.map { it.first })
        assertTrue(audioBytes.contentEquals(puts[0].second))
        val r = record(1)
        assertEquals(1, r["schema_version"]!!.jsonPrimitive.int)
        assertEquals("1.2.3", r["app_version"]!!.jsonPrimitive.content)
        assertEquals("привет дима", r["raw_text"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима.", r["model_output"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима!", r["target_text"]!!.jsonPrimitive.content)
        assertTrue(r["edited"]!!.jsonPrimitive.boolean)
        assertEquals("default.v4", r["llm"]!!.jsonObject["prompt_version"]!!.jsonPrimitive.content)
        assertEquals("parakeet", r["asr"]!!.jsonObject["model"]!!.jsonPrimitive.content)
        assertEquals("Дима", r["context"]!!.jsonObject["terms"]!!.toString().removeSurrounding("[\"", "\"]"))
        assertEquals("v1/inst-1/$uuid/audio.ogg", r["audio"]!!.jsonObject["key"]!!.jsonPrimitive.content)
        assertEquals(UploadState.UPLOADED, history.entry(id).first()!!.dataset!!.uploadState)
        assertEquals(42L, history.entry(id).first()!!.dataset!!.uploadedAtMs)
    }

    @Test
    fun anUneditedEntryUsesTheFinalTextAsTarget() = runTest {
        marked()
        uploader.run()
        val r = record(1)
        assertEquals("Привет, Дима.", r["target_text"]!!.jsonPrimitive.content)
        assertFalse(r["edited"]!!.jsonPrimitive.boolean)
    }

    @Test
    fun anUnchangedEntryIsNotUploadedAgainAndAnEditReuploads() = runTest {
        val id = marked()
        uploader.run()
        puts.clear()
        assertEquals(DatasetUploader.Result.Done(0, 1, 0, false), uploader.run())
        assertTrue(puts.isEmpty())

        history.setTarget(id, "Привет, Дима! Как дела?")
        assertEquals(UploadState.QUEUED, history.entry(id).first()!!.dataset!!.uploadState)
        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())
        assertEquals(2, puts.size)
        assertEquals("Привет, Дима! Как дела?", record(1)["target_text"]!!.jsonPrimitive.content)
    }

    @Test
    fun withoutCredentialsNothingIsSentAndEntriesStayQueued() = runTest {
        creds = null
        val id = marked()
        assertEquals(DatasetUploader.Result.NoCredentials, uploader.run())
        assertTrue(puts.isEmpty())
        assertEquals(UploadState.QUEUED, history.entry(id).first()!!.dataset!!.uploadState)
    }

    @Test
    fun aFailedAudioPutSendsNoRecordAndAsksForARetry() = runTest {
        val id = marked()
        failOn = { key -> if (key.endsWith("audio.ogg")) IOException("reset") else null }
        assertEquals(DatasetUploader.Result.Done(0, 0, 1, true), uploader.run())
        assertTrue(puts.isEmpty())
        assertEquals("network", history.entry(id).first()!!.dataset!!.uploadError)

        failOn = null
        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())
        assertNull(history.entry(id).first()!!.dataset!!.uploadError)
    }

    @Test
    fun aDeniedPutIsNotRetried() = runTest {
        val id = marked()
        failOn = { S3Exception(403, "AccessDenied") }
        assertEquals(DatasetUploader.Result.Done(0, 0, 1, false), uploader.run())
        assertEquals("s3_403", history.entry(id).first()!!.dataset!!.uploadError)
        assertEquals(UploadState.FAILED, history.entry(id).first()!!.dataset!!.uploadState)
    }

    @Test
    fun unmarkedEntriesAreNeverUploaded() = runTest {
        history.insert(entry())
        val id = marked()
        history.setDataset(id, false)
        assertEquals(DatasetUploader.Result.Done(0, 0, 0, false), uploader.run())
        assertTrue(puts.isEmpty())
    }

    @Test
    fun dailyRunIsAtElevenPmLocal() {
        val zone = java.time.ZoneId.of("Asia/Jerusalem")
        val morning = Instant.parse("2026-12-09T08:00:00Z")
        assertEquals(java.time.Duration.ofHours(13).toMillis(), AndroidDatasetSync.delayToDailyRun(morning, zone))
        val late = Instant.parse("2026-12-09T21:30:00Z")
        assertEquals(java.time.Duration.ofMinutes(23 * 60 + 30).toMillis(), AndroidDatasetSync.delayToDailyRun(late, zone))
    }

    @Test
    fun rescheduleDailyUpdatesWorkWithRecalculatedDelayForNewZone() {
        val instant = Instant.parse("2026-12-09T10:00:00Z")
        val clock = FakeClock(instant, java.time.ZoneId.of("UTC"))
        val calls = mutableListOf<Triple<String, ExistingPeriodicWorkPolicy, PeriodicWorkRequest>>()
        val record: (String, ExistingPeriodicWorkPolicy, PeriodicWorkRequest) -> Unit = { name, policy, req ->
            calls += Triple(name, policy, req)
        }

        AndroidDatasetSync.scheduleDaily(ExistingPeriodicWorkPolicy.KEEP, clock, record)
        assertEquals(1, calls.size)
        assertEquals(AndroidDatasetSync.DAILY, calls[0].first)
        assertEquals(ExistingPeriodicWorkPolicy.KEEP, calls[0].second)
        assertEquals(java.time.Duration.ofHours(13).toMillis(), calls[0].third.workSpec.initialDelay)

        clock.zoneId = java.time.ZoneId.of("Asia/Tokyo")
        AndroidDatasetSync.scheduleDaily(ExistingPeriodicWorkPolicy.UPDATE, clock, record)
        assertEquals(2, calls.size)
        assertEquals(AndroidDatasetSync.DAILY, calls[1].first)
        assertEquals(ExistingPeriodicWorkPolicy.UPDATE, calls[1].second)
        assertEquals(java.time.Duration.ofHours(4).toMillis(), calls[1].third.workSpec.initialDelay)
    }

    @Test
    fun audioExtensionComesFromTheFileName() {
        assertEquals("ogg", DatasetUploader.extensionOf("/x/y/1.ogg"))
        assertEquals("bin", DatasetUploader.extensionOf("/x/y/noext"))
        assertEquals("m4a", DatasetUploader.extensionOf("/x.y/z.M4A"))
    }
}
