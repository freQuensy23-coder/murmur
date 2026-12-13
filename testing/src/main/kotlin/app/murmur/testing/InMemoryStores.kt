package app.murmur.testing

import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.EntryId
import app.murmur.core.store.AudioRef
import app.murmur.core.store.AudioStore
import app.murmur.core.store.AudioWriter
import app.murmur.core.store.BenchmarkRecord
import app.murmur.core.store.BenchmarkRepository
import app.murmur.core.store.DatasetMark
import app.murmur.core.store.DictationMetrics
import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.HistoryRepository
import app.murmur.core.store.InstallState
import app.murmur.core.store.InstalledModelsRepository
import app.murmur.core.store.MetricsRepository
import app.murmur.core.store.Settings
import app.murmur.core.store.SettingsRepository
import app.murmur.core.store.StorageInfo
import app.murmur.core.store.TextEdit
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.map
import java.time.LocalDate

/** [writeDelayMs] = how long insert / update take (coroutine time: a pill tapped before its entry is written). */
class InMemoryHistoryRepository(var writeDelayMs: Long = 0) : HistoryRepository {
    private val rows = MutableStateFlow<List<HistoryEntry>>(emptyList())
    /** Soft-deleted ids as a flow of their own, so that a delete or restore re-emits like the Room store's queries. */
    private val deleted = MutableStateFlow<Set<EntryId>>(emptySet())
    private var nextId = 1L

    private fun visible() = combine(rows, deleted) { l, d -> l.filter { it.id !in d }.sortedByDescending { it.createdAt } }
    override fun entries(): Flow<List<HistoryEntry>> = visible()
    override fun entry(id: EntryId): Flow<HistoryEntry?> = visible().map { l -> l.firstOrNull { it.id == id } }
    override fun search(query: String, pkg: String?): Flow<List<HistoryEntry>> = visible().map { l ->
        l.filter { e -> (pkg == null || e.app.pkg == pkg) &&
            listOfNotNull(e.finalText, e.rawText, e.detectedEdit).any { fold(it).contains(fold(query)) } }
    }
    override suspend fun insert(entry: HistoryEntry): EntryId {
        if (writeDelayMs > 0) kotlinx.coroutines.delay(writeDelayMs)
        val id = EntryId(nextId++)
        val seeded = if (entry.editHistory.isEmpty()) {
            entry.copy(id = id, editHistory = TextEdit.seed(entry.rawText, entry.finalText, entry.createdAt.toEpochMilli()))
        } else {
            entry.copy(id = id)
        }
        rows.value = rows.value + seeded
        return id
    }
    override suspend fun update(entry: HistoryEntry) {
        if (writeDelayMs > 0) kotlinx.coroutines.delay(writeDelayMs)
        rows.value = rows.value.map { cur ->
            if (cur.id == entry.id) {
                val now = System.currentTimeMillis()
                val added = buildList {
                    if (entry.rawText != null && entry.rawText != cur.rawText) add(TextEdit(TextEdit.ASR, entry.rawText!!, now))
                    if (entry.finalText != null && entry.finalText != cur.finalText) add(TextEdit(TextEdit.MODEL, entry.finalText!!, now))
                }
                val history = historyOf(cur) + added
                val changed = entry.finalText != cur.finalText || entry.rawText != cur.rawText || entry.context != cur.context
                entry.copy(
                    uuid = cur.uuid,
                    dataset = cur.dataset?.let { ds -> if (changed) ds.copy(uploadedHash = null) else ds },
                    detectedEdit = cur.detectedEdit,
                    detectedEditAtMs = cur.detectedEditAtMs,
                    editHistory = history,
                )
            } else cur
        }
    }
    override suspend fun markDeleted(ids: Set<EntryId>) { deleted.value = deleted.value + ids }
    override suspend fun restore(ids: Set<EntryId>) { deleted.value = deleted.value - ids }
    override suspend fun commitDeletes() {
        val gone = deleted.value
        rows.value = rows.value.filter { it.id !in gone }
        deleted.value = emptySet()
    }
    override suspend fun deleteBefore(firstKeptDay: LocalDate): Int {
        val before = rows.value.size
        rows.value = rows.value.filter { it.dataset != null || !it.localDay.isBefore(firstKeptDay) }
        return before - rows.value.size
    }
    override suspend fun deleteAll() { rows.value = emptyList() }
    override suspend fun setDataset(id: EntryId, marked: Boolean) = edit(id) { e ->
        val uuid = e.uuid ?: java.util.UUID.randomUUID().toString()
        if (marked) e.copy(uuid = uuid, dataset = e.dataset ?: DatasetMark()) else e.copy(uuid = uuid, dataset = null)
    }
    override suspend fun setTarget(id: EntryId, target: String?, atMs: Long) = edit(id) { e ->
        val t = target?.takeIf { e.detectedEdit != null || it != e.finalText }
        val base = historyOf(e)
        val history = if (t != null && base.lastOrNull { it.source == TextEdit.HISTORY_MANUAL }?.text != t) {
            base + TextEdit(TextEdit.HISTORY_MANUAL, t, atMs)
        } else {
            base
        }
        e.copy(
            dataset = e.dataset?.copy(target = t, manualEditedAtMs = if (t != null) atMs else null, uploadedHash = null, uploadError = null),
            editHistory = history,
        )
    }
    override suspend fun recordDetectedEdit(id: EntryId, text: String, atMs: Long) = edit(id) { e ->
        val base = historyOf(e)
        val history = if (base.lastOrNull { it.source == TextEdit.FIELD_AUTO }?.text != text) {
            base + TextEdit(TextEdit.FIELD_AUTO, text, atMs)
        } else {
            base
        }
        e.copy(
            detectedEdit = text,
            detectedEditAtMs = atMs,
            editHistory = history,
            dataset = e.dataset?.copy(uploadedHash = null, uploadError = null),
        )
    }
    private fun historyOf(e: HistoryEntry): List<TextEdit> =
        if (e.editHistory.isNotEmpty()) e.editHistory else TextEdit.seed(e.rawText, e.finalText, e.createdAt.toEpochMilli())
    override suspend fun datasetEntries(): List<HistoryEntry> =
        rows.value.filter { it.dataset != null && it.id !in deleted.value }.sortedBy { it.createdAt }
    override suspend fun recordUpload(id: EntryId, hash: String, atMs: Long) = edit(id) { e ->
        e.copy(dataset = e.dataset?.copy(uploadedHash = hash, uploadedAtMs = atMs, uploadError = null))
    }
    override suspend fun recordUploadFailure(id: EntryId, code: String) = edit(id) { e -> e.copy(dataset = e.dataset?.copy(uploadError = code)) }
    private fun edit(id: EntryId, f: (HistoryEntry) -> HistoryEntry) { rows.value = rows.value.map { if (it.id == id) f(it) else it } }
    fun snapshot(): List<HistoryEntry> = rows.value

    /** As the Room store's search shadow (WP-12 `Words.fold`): case-insensitive, "ё" = "е". */
    private fun fold(s: String) = s.lowercase().replace('ё', 'е')
}

class InMemoryMetricsRepository : MetricsRepository {
    private val rows = MutableStateFlow<List<DictationMetrics>>(emptyList())
    override fun since(day: LocalDate): Flow<List<DictationMetrics>> = rows.map { l -> l.filter { !it.localDay.isBefore(day) } }
    override suspend fun add(m: DictationMetrics) { rows.value = rows.value + m }
    override suspend fun deleteBefore(day: LocalDate): Int {
        val n = rows.value.size; rows.value = rows.value.filter { !it.localDay.isBefore(day) }; return n - rows.value.size
    }
    fun snapshot() = rows.value
}

class InMemorySettingsRepository(initial: Settings = Settings()) : SettingsRepository {
    private val _settings = MutableStateFlow(initial)
    override val settings: StateFlow<Settings> = _settings.asStateFlow()
    override suspend fun update(transform: (Settings) -> Settings) { _settings.value = transform(_settings.value) }
    /** Non-suspending [update] for test setup. */
    fun edit(transform: (Settings) -> Settings) { _settings.value = transform(_settings.value) }
}

/** Every artifact is "installed" under /fake/models/<id> unless listed in [missing]. */
class FakeInstalledModelsRepository(private val missing: MutableSet<ArtifactId> = mutableSetOf()) : InstalledModelsRepository {
    private val _states = MutableStateFlow<Map<ArtifactId, InstallState>>(emptyMap())
    override val states: StateFlow<Map<ArtifactId, InstallState>> = _states.asStateFlow()
    override fun state(id: ArtifactId): Flow<InstallState> = states.map { it[id] ?: default(id) }
    private fun default(id: ArtifactId) = if (id in missing) InstallState.NotInstalled else InstallState.Installed("/fake/models/$id", 1)
    override suspend fun download(id: ArtifactId, wifiOnly: Boolean) {
        missing -= id; _states.value = _states.value + (id to InstallState.Installed("/fake/models/$id", 1))
    }
    override suspend fun pause(id: ArtifactId) {}
    override suspend fun delete(id: ArtifactId) { missing += id; _states.value = _states.value + (id to InstallState.NotInstalled) }
    override suspend fun storage() = StorageInfo(modelsBytes = 2_400_000_000, freeBytes = 181_000_000_000)
    fun isInstalled(id: ArtifactId) = id !in missing
}

class InMemoryBenchmarkRepository : BenchmarkRepository {
    private val rows = MutableStateFlow<List<BenchmarkRecord>>(emptyList())
    /** Newest record per unit, newest first (the BenchmarkRepository contract, as the Room store does). */
    override fun latest(id: ArtifactId): Flow<List<BenchmarkRecord>> =
        rows.map { l -> l.filter { it.artifactId == id }.sortedByDescending { it.atEpochMs }.distinctBy { it.unit } }
    /** Searches every saved record, so an invalid newer run never hides an older valid one. */
    override suspend fun latestValid(id: ArtifactId, unit: ComputeUnit): BenchmarkRecord? =
        rows.value.filter { it.artifactId == id && it.unit == unit && it.result.valid }.maxByOrNull { it.atEpochMs }
    override suspend fun save(record: BenchmarkRecord) { rows.value = rows.value + record }
}

/** [readDelayMs] = how long readPcm takes (coroutine time; the real store decodes Ogg/Opus). */
class InMemoryAudioStore(var readDelayMs: Long = 0) : AudioStore {
    val files = mutableMapOf<String, ShortArray>()
    private val refs = mutableMapOf<String, AudioRef>()
    override fun newWriter(key: String): AudioWriter = object : AudioWriter {
        private val buf = ArrayList<Short>()
        override fun write(samples: ShortArray, count: Int) { for (i in 0 until count) buf += samples[i] }
        override suspend fun close(): AudioRef? {
            if (buf.isEmpty()) return null
            val path = "mem://audio/$key.ogg"
            files[path] = buf.toShortArray()
            return AudioRef(path, buf.size * 1000L / 16_000, buf.size * 2L / 10, "opus").also { refs[path] = it }
        }
        override fun discard() { buf.clear() }
    }
    override suspend fun delete(ref: AudioRef) { files.remove(ref.path); refs.remove(ref.path) }
    override suspend fun listAll(): List<AudioRef> = refs.values.toList()
    override suspend fun readPcm(ref: AudioRef): ShortArray? {
        if (readDelayMs > 0) kotlinx.coroutines.delay(readDelayMs)
        return files[ref.path]
    }
    override suspend fun exists(ref: AudioRef) = ref.path in files
}
