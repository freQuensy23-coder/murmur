package app.murmur.core.store

import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.MurmurError
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.serialization.Serializable

/** Install state of one catalog artifact (Model hub row states, DESIGN 6.4). */
sealed interface InstallState {
    data object NotInstalled : InstallState
    data class Queued(val wifiOnly: Boolean) : InstallState
    data class Downloading(val bytesDone: Long, val bytesTotal: Long, val bytesPerSec: Long) : InstallState
    data class Paused(val bytesDone: Long, val bytesTotal: Long, val reason: MurmurError) : InstallState
    data object Verifying : InstallState
    data object Extracting : InstallState
    /**
     * After extraction: EnginePreparer proves a real load on each usable unit (+ a 1 s decode for ASR) and builds the
     * LLM prefix snapshot (ARCHITECTURE 8.5). DESIGN "Preparing for NPU".
     */
    data class Preparing(val progress: Float) : InstallState
    /**
     * The files in [dir] are verified and usable. An outdated install (the catalog lists other weights) is still
     * Installed: dictation keeps using it until an update has been downloaded and verified; [update] says so.
     */
    data class Installed(
        val dir: String,
        val bytesOnDisk: Long,
        /** File name -> sha256 of the files really in [dir] (installed.json); a name is missing when not known. */
        val sha256: Map<String, String> = emptyMap(),
        /** installed.json timestamp: names the install when its hashes are not known (legacy markers). */
        val installedAtMs: Long = 0,
        /** Non-null: the catalog lists other weights for this artifact (DESIGN 6.4 "Update"). */
        val update: ModelUpdate? = null,
    ) : InstallState
    data class Failed(val error: MurmurError) : InstallState
}

/**
 * New weights for an installed artifact. [progress] = the staged download (Queued, Downloading, Paused, Verifying,
 * Extracting, Preparing or Failed); null = available, not started. The installed files stay in use meanwhile.
 */
data class ModelUpdate(val downloadBytes: Long, val progress: InstallState? = null)

interface InstalledModelsRepository {
    val states: StateFlow<Map<ArtifactId, InstallState>>
    fun state(id: ArtifactId): Flow<InstallState>
    suspend fun download(id: ArtifactId, wifiOnly: Boolean)
    /**
     * Downloads the catalog's weights of an outdated installed artifact ([InstallState.Installed.update]) next to the
     * installed ones and swaps them in once verified. A no-op when the artifact is up to date.
     */
    suspend fun update(id: ArtifactId, wifiOnly: Boolean) = download(id, wifiOnly)
    /** Stops an update and deletes its staged files; the installed weights stay. */
    suspend fun cancelUpdate(id: ArtifactId) {}
    suspend fun pause(id: ArtifactId)
    suspend fun delete(id: ArtifactId)
    suspend fun storage(): StorageInfo
}

data class StorageInfo(val modelsBytes: Long, val freeBytes: Long)

/** Benchmark results (stored per model, artifact, unit, app version and build fingerprint, DESIGN 6.4). */
@Serializable
data class BenchmarkRecord(
    val artifactId: ArtifactId,
    val unit: ComputeUnit,
    val appVersion: String,
    val buildFingerprint: String,
    val atEpochMs: Long,
    val result: BenchmarkResultData,
    /**
     * Measurement context (ARCHITECTURE 10 "record notes"), numbers and codes only: thermal status before/after,
     * the raw memory readings behind peakMemMb, wall time of the unit, LLM synthetic pp512/tg128 speeds and prefix
     * prefill, per-page OCR times. Keys: `BenchNotes` in :core:benchmark.
     */
    val notes: Map<String, String> = emptyMap(),
)

/**
 * [valid] = the correctness gate of ARCHITECTURE 10 passed (ASR: WER <= 20 % and <= CPU WER + 5 pp when a CPU record
 * exists; LLM: non-empty output and stop reason EOG, facts only). Invalid records are stored and shown
 * ("Results look wrong on NPU") but never used for unit selection (BenchLookup returns null).
 */
@Serializable
sealed interface BenchmarkResultData {
    val valid: Boolean
    /**
     * Machine code when invalid ("wer_high", "wer_above_cpu", "empty", "early_stop"). Records saved by v0.2.4 and
     * earlier may also hold "guard_fallback" or "wrong_script" (output heuristics since removed); they load unchanged.
     */
    val invalidReason: String?

    @Serializable @kotlinx.serialization.SerialName("asr")
    data class Asr(
        val rtfx: Double,            // audio ms / sum of decode ms; clips pushed as fast as accept() allows (not real time)
        val tailMs: Long,            // finish() latency of the last segment (what the user waits for)
        val loadMsCold: Long,
        val loadMsWarm: Long?,
        val peakMemMb: Long,
        val ranOn: String,           // unit actually used (may differ from the badge)
        val perClip: List<ClipResult>,
        override val valid: Boolean = true,
        override val invalidReason: String? = null,
    ) : BenchmarkResultData

    @Serializable @kotlinx.serialization.SerialName("llm")
    data class Llm(
        val decodeTps: Double,
        val prefillTps: Double,
        val ttftMs: Double,
        val e2eMs: Double,           // fixed cleanup case end to end
        val loadMsCold: Long,
        val peakMemMb: Long,
        val ranOn: String,
        val unitShare: Double?,
        /**
         * LlmStats.stopReason of the fixed case, an input of the validity gate. (Records of v0.2.4 and earlier also
         * hold a "guardAction" key; the row decoder ignores unknown keys, so they load unchanged.)
         */
        val stopReason: Int = 0,
        override val valid: Boolean = true,
        override val invalidReason: String? = null,
    ) : BenchmarkResultData

    @Serializable @kotlinx.serialization.SerialName("ocr")
    data class Ocr(
        val msPerScreenshot: Long, val boxes: Int, val loadMsCold: Long, val peakMemMb: Long, val ranOn: String,
        override val valid: Boolean = true,
        override val invalidReason: String? = null,
    ) : BenchmarkResultData
}

@Serializable
data class ClipResult(val clip: String, val audioMs: Long, val processMs: Long, val wer: Double?)

interface BenchmarkRepository {
    /** The newest record of each unit of [id] (valid or not), newest first: what the hub's benchmark rows show. */
    fun latest(id: ArtifactId): Flow<List<BenchmarkRecord>>
    suspend fun save(record: BenchmarkRecord)

    /**
     * The newest record of ([id], [unit]) whose [BenchmarkResultData.valid] is true, or null: the last good run, for
     * display ("last good result"). Not a selection input (ADR-071): unit ranking, CleanupBudget's LLM speed and the
     * adaptive timeouts use the newest record of ([id], [unit]) from [latest], and an invalid newest record means no
     * score and no speed (core:benchmark BenchScores, ADR-080). An invalid run never hides an older valid one here. The default filters [latest] (newest per unit), so an implementation that keeps older
     * records must override it (the Room store with a query, the :testing fake over all rows).
     */
    suspend fun latestValid(id: ArtifactId, unit: ComputeUnit): BenchmarkRecord? =
        latest(id).first().filter { it.unit == unit && it.result.valid }.maxByOrNull { it.atEpochMs }
}
