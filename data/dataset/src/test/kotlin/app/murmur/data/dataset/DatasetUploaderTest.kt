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
import app.murmur.core.store.TextEdit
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
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.long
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

    @Test
    fun recordJsonDistinguishesModelDetectedAndManualEditsWithFullVersions() = runTest {
        val base = entry().copy(app = AppRef("org.telegram.messenger", "Telegram", "Дима Соколов"))
        val id = history.insert(base)
        history.setDataset(id, true)

        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())
        val rModel = record(1)
        assertEquals("model", rModel["target_source"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима.", rModel["target_text"]!!.jsonPrimitive.content)
        assertFalse(rModel["edited"]!!.jsonPrimitive.boolean)
        assertFalse(rModel["edited_manual"]!!.jsonPrimitive.boolean)
        assertFalse(rModel["edited_detected"]!!.jsonPrimitive.boolean)
        assertEquals(JsonNull, rModel["detected_edit"])
        assertEquals(JsonNull, rModel["manual_target"])
        assertEquals("Дима Соколов", rModel["app"]!!.jsonObject["conversation"]!!.jsonPrimitive.content)
        assertEquals("commit_text", rModel["insert_method"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, rModel["failure_code"])
        assertEquals(3000L, rModel["timings"]!!.jsonObject["record_ms"]!!.jsonPrimitive.long)
        assertEquals(listOf("asr", "model"), rModel["versions"]!!.jsonArray.map { it.jsonObject["source"]!!.jsonPrimitive.content })

        val hashBefore = DatasetRecord.contentHash(history.entry(id).first()!!, "inst-1", null)
        history.recordDetectedEdit(id, "Привет, Дима! Как дела?", 1_765_274_410_000L)
        val hashAfterDetected = DatasetRecord.contentHash(history.entry(id).first()!!, "inst-1", null)
        assertTrue(hashBefore != hashAfterDetected)

        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())
        val rDetected = record(3)
        assertEquals("detected", rDetected["target_source"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима! Как дела?", rDetected["target_text"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима! Как дела?", rDetected["detected_edit"]!!.jsonPrimitive.content)
        assertEquals(Instant.ofEpochMilli(1_765_274_410_000L).toString(), rDetected["detected_edit_at"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, rDetected["manual_target"])
        assertTrue(rDetected["edited"]!!.jsonPrimitive.boolean)
        assertTrue(rDetected["edited_detected"]!!.jsonPrimitive.boolean)
        assertFalse(rDetected["edited_manual"]!!.jsonPrimitive.boolean)
        assertEquals(
            listOf("asr", "model", "field_auto"),
            rDetected["versions"]!!.jsonArray.map { it.jsonObject["source"]!!.jsonPrimitive.content },
        )

        history.setTarget(id, "Привет, Дима! Как дела сегодня?", 1_765_274_460_000L)
        assertEquals(DatasetUploader.Result.Done(1, 0, 0, false), uploader.run())
        val rManual = record(5)
        assertEquals("manual", rManual["target_source"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима! Как дела сегодня?", rManual["target_text"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима! Как дела?", rManual["detected_edit"]!!.jsonPrimitive.content)
        assertEquals("Привет, Дима! Как дела сегодня?", rManual["manual_target"]!!.jsonPrimitive.content)
        assertEquals(Instant.ofEpochMilli(1_765_274_460_000L).toString(), rManual["manual_edited_at"]!!.jsonPrimitive.content)
        assertTrue(rManual["edited"]!!.jsonPrimitive.boolean)
        assertTrue(rManual["edited_detected"]!!.jsonPrimitive.boolean)
        assertTrue(rManual["edited_manual"]!!.jsonPrimitive.boolean)
        assertEquals(
            listOf("asr", "model", "field_auto", "history_manual"),
            rManual["versions"]!!.jsonArray.map { it.jsonObject["source"]!!.jsonPrimitive.content },
        )
    }

    @Test
    fun recordJsonSynthesizesVersionsWhenOlderRowHasEmptyEditHistory() {
        val legacy = entry().copy(
            uuid = "legacy-uuid",
            detectedEdit = "Привет, Дима!",
            detectedEditAtMs = 1_765_274_420_000L,
            dataset = app.murmur.core.store.DatasetMark(target = "Привет, Дима!!", manualEditedAtMs = 1_765_274_480_000L),
            editHistory = emptyList(),
        )
        val json = Json.parseToJsonElement(DatasetRecord.build(legacy, "inst-1", "1.0.0", null).decodeToString()).jsonObject
        val versions = json["versions"]!!.jsonArray
        assertEquals(
            listOf(TextEdit.ASR, TextEdit.MODEL, TextEdit.FIELD_AUTO, TextEdit.HISTORY_MANUAL),
            versions.map { it.jsonObject["source"]!!.jsonPrimitive.content },
        )
    }

    @Test
    fun midBatchUnmarkPreventsUploadingOptedOutEntry() = runTest {
        val history = InMemoryHistoryRepository()
        val id1 = history.insert(entry())
        val id2 = history.insert(entry().copy(rawText = "second raw", finalText = "Second final"))
        history.setDataset(id1, true)
        history.setDataset(id2, true)
        val puts = mutableListOf<String>()
        val uploader = DatasetUploader(
            history = history,
            credentials = { Credentials("AK", "SK") },
            installId = { "inst-1" },
            appVersion = "1.0.0",
            readAudio = { "OGG".toByteArray() },
            client = {
                ObjectPut { key, _, _ ->
                    puts += key
                    if (key.endsWith("record.json") && puts.count { it.endsWith("record.json") } == 1) {
                        kotlinx.coroutines.runBlocking { history.setDataset(id2, false) }
                    }
                    "etag"
                }
            },
            now = { 1_765_274_500_000L },
        )
        assertEquals(DatasetUploader.Result.Done(uploaded = 1, unchanged = 0, failed = 0, retry = false), uploader.run())
        assertEquals(2, puts.size)
        assertNull(history.entry(id2).first()!!.dataset)
    }
}
