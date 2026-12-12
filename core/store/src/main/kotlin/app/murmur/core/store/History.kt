package app.murmur.core.store

import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.EntryId
import app.murmur.core.model.ModelId
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import java.time.Instant
import java.time.LocalDate

/**
 * One dictation in History (DESIGN 6.3). Text, compressed audio and the context the cleanup saw ([context], ADR-094).
 * Auto-deleted with its audio at local midnight once [localDay] < today - (retentionDays - 1).
 * Entries in the dataset ([dataset] non-null) are kept until the user removes them.
 */
data class HistoryEntry(
    val id: EntryId,
    val createdAt: Instant,
    /** Local calendar day at creation (retention is per calendar day, DESIGN decision 4). */
    val localDay: LocalDate,
    val app: AppRef,
    val status: EntryStatus,
    /** Inserted/copied text (null for Failed). */
    val finalText: String?,
    /** Raw ASR transcript (null when nothing was recognised). */
    val rawText: String?,
    val language: String?,
    val asr: ModelUse?,
    val cleanup: CleanupUse?,
    val audio: AudioRef?,
    val timings: Timings,
    val insertMethod: InsertMethod?,
    /** MurmurError.code when status = FAILED or cleanup was skipped. */
    val failureCode: String?,
    /** Re-polish keeps [rawText] and replaces [finalText]; this counts the versions. */
    val revision: Int = 1,
    /** Words of screen text the cleanup saw. */
    val contextWords: Int? = null,
    val context: EntryContext? = null,
    /** Stable id of the entry outside this device (dataset object keys). */
    val uuid: String? = null,
    val dataset: DatasetMark? = null,
)

/**
 * What the cleanup model saw besides the transcript: the ctx v2 packet as JSON ([ctx]), the rendered `<context>`
 * block ([rendered]), the screen terms it listed and the prompt version.
 */
@Serializable
data class EntryContext(
    val ctx: JsonObject? = null,
    val rendered: String? = null,
    val terms: List<String> = emptyList(),
    @SerialName("prompt_version") val promptVersion: String? = null,
) {
    fun toJson(): String = json.encodeToString(serializer(), this)

    companion object {
        private val json = Json { ignoreUnknownKeys = true; explicitNulls = false }

        fun fromJson(s: String): EntryContext? = runCatching { json.decodeFromString(serializer(), s) }.getOrNull()

        /** The terms of a rendered context block's "Terms on screen:" line. */
        fun termsOf(rendered: String?): List<String> =
            rendered?.lineSequence()?.firstOrNull { it.startsWith(TERMS_PREFIX) }
                ?.removePrefix(TERMS_PREFIX)?.split("; ")?.map { it.trim() }?.filter { it.isNotEmpty() }.orEmpty()

        private const val TERMS_PREFIX = "Terms on screen: "
    }
}

/** The entry is in the dataset: kept past retention, uploaded daily. [target] = the user's expected text (null = final). */
data class DatasetMark(
    val target: String? = null,
    val uploadedHash: String? = null,
    val uploadedAtMs: Long? = null,
    val uploadError: String? = null,
)

/** App the dictation went to. [conversation] = window title when the app exposes it ("Telegram · Дима"). */
data class AppRef(val pkg: String, val label: String?, val conversation: String?)

enum class EntryStatus { INSERTED, COPIED, FAILED }

enum class InsertMethod { COMMIT_TEXT, PASTE, SET_TEXT, CLIPBOARD_ONLY }

data class ModelUse(val modelId: ModelId, val artifactId: ArtifactId, val unit: ComputeUnit)

data class CleanupUse(
    val model: ModelUse?,
    /** Prompt profile + "edited" flag, e.g. "default.v1" / "default.v1+edited" (README rule 1). */
    val promptVersion: String,
    /** prompts/guard.py action/reason, or "skipped:<code>" (DESIGN "Inserted, no cleanup"). */
    val outcome: String,
    val tone: String?,
)

data class AudioRef(val path: String, val durationMs: Long, val bytes: Long, val codec: String)

data class Timings(
    val recordMs: Long,
    val speechMs: Long,
    /** Stop tap -> text inserted or copied ("Ready after you stop"). */
    val stopToDoneMs: Long?,
    val asrTailMs: Long?,
    val llmMs: Long?,
    val ocrMs: Long?,
)

interface HistoryRepository {
    /** Newest first; the list screen groups by [HistoryEntry.localDay]. */
    fun entries(): Flow<List<HistoryEntry>>
    fun entry(id: EntryId): Flow<HistoryEntry?>
    /** Searches finalText and rawText (DESIGN 6.3 search). */
    fun search(query: String, pkg: String? = null): Flow<List<HistoryEntry>>
    suspend fun insert(entry: HistoryEntry): EntryId
    suspend fun update(entry: HistoryEntry)
    /** Soft-delete for the Undo snackbar; [commitDeletes] removes rows + audio files. */
    suspend fun markDeleted(ids: Set<EntryId>)
    suspend fun restore(ids: Set<EntryId>)
    suspend fun commitDeletes()
    /** Retention: delete every entry (and its audio) with localDay < [firstKeptDay]. Returns the count. */
    suspend fun deleteBefore(firstKeptDay: LocalDate): Int
    suspend fun deleteAll()

    /** Adds [id] to the dataset (exempt from retention) or returns it to normal retention. */
    suspend fun setDataset(id: EntryId, marked: Boolean)
    /** The expected text of a dataset entry; null or the final text itself = not edited. */
    suspend fun setTarget(id: EntryId, target: String?)
    /** Dataset entries, deleted ones excluded. */
    suspend fun datasetEntries(): List<HistoryEntry>
    suspend fun recordUpload(id: EntryId, hash: String, atMs: Long)
    suspend fun recordUploadFailure(id: EntryId, code: String)
}
