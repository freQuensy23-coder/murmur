package app.murmur.shell

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.work.WorkInfo
import androidx.work.WorkManager
import app.murmur.MainActivity
import app.murmur.MurmurApp
import app.murmur.core.context.AppInfo
import app.murmur.core.context.CtxV2
import app.murmur.core.context.FieldInfo
import app.murmur.core.context.Privacy
import app.murmur.core.context.Screen
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.EntryId
import app.murmur.core.model.ModelId
import app.murmur.core.ocr.OcrLine
import app.murmur.core.store.AppRef
import app.murmur.core.store.CleanupUse
import app.murmur.core.store.EntryContext
import app.murmur.core.store.EntryStatus
import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.InsertMethod
import app.murmur.core.store.ModelUse
import app.murmur.core.store.Timings
import app.murmur.core.store.UploadState
import app.murmur.core.store.uploadState
import app.murmur.data.dataset.AndroidDatasetSync
import app.murmur.data.dataset.DatasetRecord
import app.murmur.data.dataset.DatasetUploader
import app.murmur.feature.history.ui.HistoryTags
import app.murmur.shell.Device.waitForTag
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.jsonObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import kotlin.math.PI
import kotlin.math.sin

/**
 * ADR-094 end to end on the real container (`-e murmurFake off`) against the real bucket: an entry with stored context
 * is opened, added to the dataset and its expected text edited in the UI; the upload worker then runs through
 * WorkManager. The write-only key comes from the instrumentation arguments `datasetKeyId` / `datasetSecret` (skipped
 * without them). The object keys are written to `<externalFiles>/dataset-e2e/keys.txt` for the server-side check.
 */
@RunWith(AndroidJUnit4::class)
class DatasetUploadE2eTest {
    @get:Rule
    val compose = createEmptyComposeRule()
    private var scenario: ActivityScenario<MainActivity>? = null
    private val args get() = InstrumentationRegistry.getArguments()

    @After
    fun tearDown() {
        scenario?.close()
        Device.finishAll()
    }

    @Test
    fun anEntryAddedToTheDatasetIsEditedAndUploaded() = runBlocking {
        val keyId = args.getString("datasetKeyId")
        val secret = args.getString("datasetSecret")
        assumeTrue("pass -e datasetKeyId and -e datasetSecret", !keyId.isNullOrBlank() && !secret.isNullOrBlank())
        val app = (Device.context.applicationContext as MurmurApp).container!!
        assumeFalse("run with -e murmurFake off", app.fakeContainer)
        val sync = checkNotNull(app.datasetSync)
        app.settings.update { it.copy(onboardingDone = true) }

        val id = app.history.insert(entry(app))
        app.history.recordDetectedEdit(id, DETECTED_EDIT, System.currentTimeMillis())
        scenario = ActivityScenario.launch(DeepLink.intent(Device.context, DeepLink.Entry(id)))
        compose.waitForTag("detail-entry-${id.value}")

        compose.onNodeWithTag(HistoryTags.CONTEXT_TOGGLE, useUnmergedTree = true).performScrollTo().performClick()
        compose.waitForTag(HistoryTags.CONTEXT_DETAILS)
        compose.onNodeWithTag(HistoryTags.CONTEXT_TOGGLE, useUnmergedTree = true).performScrollTo()
        Device.shot("dataset-1-context")

        compose.onNodeWithTag(HistoryTags.DATASET_TOGGLE).performScrollTo().performClick()
        compose.waitForTag(HistoryTags.EDIT_TARGET)
        Device.waitFor(5_000, "the entry in the dataset") { runBlocking { app.history.entry(id).first()?.dataset != null } }
        compose.waitForTag(HistoryTags.TARGET_LABEL)
        compose.onNodeWithTag(HistoryTags.TARGET_TEXT).performScrollTo()
        Device.shot("dataset-2-detected")

        compose.onNodeWithTag(HistoryTags.EDIT_TARGET).performScrollTo().performClick()
        compose.waitForTag(HistoryTags.TARGET_FIELD)
        compose.onNodeWithTag(HistoryTags.TARGET_FIELD).performTextReplacement(TARGET)
        compose.onNodeWithTag(HistoryTags.TARGET_SAVE).performScrollTo().performClick()
        Device.waitFor(5_000, "the edited target") { runBlocking { app.history.entry(id).first()?.dataset?.target == TARGET } }
        compose.waitForTag(HistoryTags.TARGET_TEXT)
        compose.onNodeWithTag(HistoryTags.TARGET_TEXT).performScrollTo()
        Device.shot("dataset-3-edited")

        sync.setCredentials(keyId!!, secret!!)
        val work = WorkManager.getInstance(Device.context)
        sync.uploadNow()
        Device.waitFor(120_000, "the upload worker") {
            work.getWorkInfosForUniqueWork(AndroidDatasetSync.NOW).get().any { it.state == WorkInfo.State.SUCCEEDED }
        }
        val stored = app.history.entry(id).first()!!
        assertEquals("upload error ${stored.dataset?.uploadError}", UploadState.UPLOADED, stored.dataset!!.uploadState)
        assertEquals(DETECTED_EDIT, stored.detectedEdit)
        compose.waitForTag(HistoryTags.UPLOAD_STATUS)
        compose.onNodeWithTag(HistoryTags.DETECTED_EDIT).performScrollTo().assertIsDisplayed()
        Device.shot("dataset-4-uploaded")

        val install = sync.installId()
        val uuid = stored.uuid!!
        val ext = DatasetUploader.extensionOf(stored.audio!!.path)
        val dir = File(Device.context.getExternalFilesDir(null), "dataset-e2e").apply { mkdirs() }
        File(dir, "keys.txt").writeText(
            listOf(DatasetRecord.audioKey(install, uuid, ext), DatasetRecord.recordKey(install, uuid), TARGET, DETECTED_EDIT).joinToString("\n"),
        )
        assertEquals(DatasetUploader.Result.Done(0, 1, 0, false), sync.runOnce())
    }

    private suspend fun entry(app: app.murmur.AppContainer): HistoryEntry {
        val created = Instant.now()
        val writer = app.audioStore.newWriter("${created.toEpochMilli()}-e2e")
        val pcm = ShortArray(16_000 * 2) { i -> (sin(2 * PI * 440 * i / 16_000.0) * 6_000).toInt().toShort() }
        writer.write(pcm, pcm.size)
        val audio = writer.close()
        val ctx = CtxV2(
            app = AppInfo(pkg = "org.telegram.messenger", label = "Telegram", category = "chat"),
            field = FieldInfo(kind = "message", hint = "Message", beforeCursor = "Ок, "),
            screen = Screen(
                size = listOf(1080, 2520),
                lines = listOf(
                    OcrLine("Дима Соколов", 0.98, listOf(40, 120, 520, 170)),
                    OcrLine("Созвон в понедельник в 10:00?", 0.95, listOf(40, 900, 900, 950)),
                    OcrLine("Murmur", 0.97, listOf(40, 1000, 300, 1050)),
                ),
            ),
            privacy = Privacy(),
        )
        val rendered = app.renderer.renderContext(ctx)
        return HistoryEntry(
            id = EntryId(0),
            createdAt = created,
            localDay = LocalDate.ofInstant(created, ZoneId.systemDefault()),
            app = AppRef("org.telegram.messenger", "Telegram", "Дима Соколов"),
            status = EntryStatus.INSERTED,
            finalText = "Да, созвон в понедельник в 10 подходит",
            rawText = "да созвон в понедельник в десять подходит",
            language = "ru",
            asr = ModelUse(ModelId("parakeet-tdt-0.6b-v3"), ArtifactId("parakeet-tdt-0.6b-v3@cpu"), ComputeUnit.CPU),
            cleanup = CleanupUse(ModelUse(ModelId("qwen3.5-0.8b"), ArtifactId("qwen3.5-0.8b@cpu"), ComputeUnit.CPU), "default.v4", "accept", null),
            audio = audio,
            timings = Timings(2_000, 1_800, 900, 200, 600, 150),
            insertMethod = InsertMethod.COMMIT_TEXT,
            failureCode = null,
            contextWords = 9,
            context = EntryContext(
                ctx = CtxV2.json.encodeToJsonElement(CtxV2.serializer(), ctx).jsonObject,
                rendered = rendered,
                terms = EntryContext.termsOf(rendered),
                promptVersion = "default.v4",
            ),
        )
    }

    private companion object {
        const val DETECTED_EDIT = "Да, созвон в понедельник в 10:00 подходит"
        const val TARGET = "Да, созвон в понедельник в 10:00 подходит."
    }
}
