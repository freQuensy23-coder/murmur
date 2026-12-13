package app.murmur.data.db

import androidx.room.withTransaction
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.model.EntryId
import app.murmur.core.model.MurmurError
import app.murmur.core.store.AudioRef
import app.murmur.core.store.AudioStore
import app.murmur.core.store.BenchmarkRecord
import app.murmur.core.store.BenchmarkRepository
import app.murmur.core.store.DictationMetrics
import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.HistoryRepository
import app.murmur.core.store.MetricsRepository
import app.murmur.core.store.TextEdit
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.time.LocalDate
import java.util.UUID
import kotlin.coroutines.cancellation.CancellationException

/**
 * History rows + their audio files (DESIGN 6.3). Every deletion removes the audio files first and the rows second, so a
 * crash in between never leaves a private recording behind without its row: the rows that remain are still pending or
 * expired, and the next commit or retention run ([Retention.runAtStart]) removes them. A file that could not be deleted
 * becomes an orphan, swept at the next start.
 */
class RoomHistoryRepository(
    private val db: MurmurDatabase,
    private val audio: AudioStore,
    private val io: CoroutineDispatcher = Dispatchers.IO,
) : HistoryRepository {
    private val dao = db.history()
    /** Serialises the read-delete sequences so that a restore never races a commit of the same rows. */
    private val deletes = Mutex()

    override fun entries(): Flow<List<HistoryEntry>> = dao.visible().map { rows -> rows.map { it.toEntry() } }

    override fun entry(id: EntryId): Flow<HistoryEntry?> = dao.visibleById(id.value).map { it?.toEntry() }.distinctUntilChanged()

    override fun search(query: String, pkg: String?): Flow<List<HistoryEntry>> =
        dao.search(SearchText.pattern(query), pkg).map { rows -> rows.map { it.toEntry() } }

    /** The id of [entry] is ignored: Room assigns it. */
    override suspend fun insert(entry: HistoryEntry): EntryId = withContext(io) {
        val seeded = if (entry.editHistory.isEmpty()) {
            entry.copy(editHistory = TextEdit.seed(entry.rawText, entry.finalText, entry.createdAt.toEpochMilli()))
        } else {
            entry
        }
        EntryId(dao.insert(seeded.toRow(id = 0)))
    }

    /**
     * Re-polish and late fields; keeps the row's pending-delete flag (an entry deleted meanwhile stays deleted), its
     * uuid and dataset state. A changed text marks a dataset entry for upload again.
     */
    override suspend fun update(entry: HistoryEntry) = withContext(io) {
        db.withTransaction {
            val current = dao.row(entry.id.value) ?: return@withTransaction
            val row = entry.toRow(pendingDelete = current.pendingDelete)
            val changed = row.finalText != current.finalText || row.rawText != current.rawText || row.contextJson != current.contextJson
            val now = System.currentTimeMillis()
            val added = buildList {
                if (row.rawText != null && row.rawText != current.rawText) add(TextEdit(TextEdit.ASR, row.rawText, now))
                if (row.finalText != null && row.finalText != current.finalText) add(TextEdit(TextEdit.MODEL, row.finalText, now))
            }
            val updatedHistory = historyOf(current) + added
            dao.update(
                row.copy(
                    uuid = current.uuid,
                    dataset = current.dataset,
                    datasetTarget = current.datasetTarget,
                    manualEditedAtMs = current.manualEditedAtMs,
                    detectedEdit = current.detectedEdit,
                    detectedEditAtMs = current.detectedEditAtMs,
                    editHistoryJson = updatedHistory.takeIf { it.isNotEmpty() }?.let(TextEdit::encodeList),
                    uploadedHash = current.uploadedHash.takeUnless { changed },
                    uploadedAtMs = current.uploadedAtMs,
                    uploadError = current.uploadError,
                    searchText = SearchText.of(row.finalText, row.rawText, current.detectedEdit),
                ),
            )
        }
    }

    override suspend fun setDataset(id: EntryId, marked: Boolean) = edit(id) { r ->
        r.copy(uuid = r.uuid ?: UUID.randomUUID().toString(), dataset = marked)
    }

    override suspend fun setTarget(id: EntryId, target: String?, atMs: Long) = edit(id) { r ->
        val effective = target?.takeIf { r.detectedEdit != null || it != r.finalText }
        val history = historyOf(r)
        val updatedHistory = if (effective != null && history.lastOrNull { it.source == TextEdit.HISTORY_MANUAL }?.text != effective) {
            history + TextEdit(TextEdit.HISTORY_MANUAL, effective, atMs)
        } else {
            history
        }
        r.copy(
            datasetTarget = effective,
            manualEditedAtMs = if (effective != null) atMs else null,
            editHistoryJson = updatedHistory.takeIf { it.isNotEmpty() }?.let(TextEdit::encodeList),
            uploadedHash = null,
            uploadError = null,
        )
    }

    override suspend fun recordDetectedEdit(id: EntryId, text: String, atMs: Long) = edit(id) { r ->
        val history = historyOf(r)
        val updatedHistory = if (history.lastOrNull { it.source == TextEdit.FIELD_AUTO }?.text != text) {
            history + TextEdit(TextEdit.FIELD_AUTO, text, atMs)
        } else {
            history
        }
        r.copy(
            detectedEdit = text,
            detectedEditAtMs = atMs,
            editHistoryJson = updatedHistory.takeIf { it.isNotEmpty() }?.let(TextEdit::encodeList),
            uploadedHash = if (r.dataset) null else r.uploadedHash,
            uploadError = if (r.dataset) null else r.uploadError,
            searchText = SearchText.of(r.finalText, r.rawText, text),
        )
    }

    private fun historyOf(r: HistoryRow): List<TextEdit> {
        val decoded = TextEdit.decodeList(r.editHistoryJson)
        return if (decoded.isNotEmpty()) decoded else TextEdit.seed(r.rawText, r.finalText, r.createdAtMs)
    }

    override suspend fun datasetEntries(): List<HistoryEntry> = withContext(io) { dao.datasetRows().map { it.toEntry() } }

    override suspend fun recordUpload(id: EntryId, hash: String, atMs: Long) = edit(id) { r ->
        r.copy(uploadedHash = hash, uploadedAtMs = atMs, uploadError = null)
    }

    override suspend fun recordUploadFailure(id: EntryId, code: String) = edit(id) { r -> r.copy(uploadError = code) }

    private suspend fun edit(id: EntryId, f: (HistoryRow) -> HistoryRow) = withContext(io) {
        db.withTransaction { dao.row(id.value)?.let { dao.update(f(it)) } }
        Unit
    }

    override suspend fun markDeleted(ids: Set<EntryId>) = withContext(io) {
        deletes.withLock { ids.chunked(CHUNK).forEach { c -> dao.setPendingDelete(c.map { it.value }, true) } }
    }

    override suspend fun restore(ids: Set<EntryId>) = withContext(io) {
        deletes.withLock { ids.chunked(CHUNK).forEach { c -> dao.setPendingDelete(c.map { it.value }, false) } }
    }

    override suspend fun commitDeletes() = withContext(io) { deletes.withLock { remove(dao.pending()) }; Unit }

    override suspend fun deleteBefore(firstKeptDay: LocalDate): Int =
        withContext(io) { deletes.withLock { remove(dao.before(firstKeptDay.toString())) } }

    override suspend fun deleteAll() = withContext(io) { deletes.withLock { remove(dao.allRows()) }; Unit }

    /** Audio files first, then exactly these rows. Returns the number of rows deleted. */
    private suspend fun remove(rows: List<HistoryRow>): Int {
        if (rows.isEmpty()) return 0
        for (row in rows) row.audioRef()?.let { deleteAudio(it) }
        return rows.map { it.id }.chunked(CHUNK).sumOf { dao.deleteIds(it) }
    }

    /** A file that cannot be deleted now is left for the orphan sweep; the row still goes (the user asked for it). */
    private suspend fun deleteAudio(ref: AudioRef) {
        try {
            audio.delete(ref)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            DbLog.code(MurmurError.StorageFailed(null).code, "audio_delete")
        }
    }

    private companion object {
        /** Below SQLite's bound-variable limit on every API level. */
        const val CHUNK = 500
    }
}

/** Numbers-only rows (ADR-035: kept [app.murmur.core.store.RetentionPolicy.STATS_DAYS] days, independent of history). */
class RoomMetricsRepository(
    db: MurmurDatabase,
    private val io: CoroutineDispatcher = Dispatchers.IO,
) : MetricsRepository {
    private val dao = db.metrics()

    override fun since(day: LocalDate): Flow<List<DictationMetrics>> = dao.since(day.toString()).map { rows -> rows.map { it.toMetrics() } }

    override suspend fun add(m: DictationMetrics) = withContext(io) { dao.insert(m.toRow()) }

    override suspend fun deleteBefore(day: LocalDate): Int = withContext(io) { dao.deleteBefore(day.toString()) }
}

/**
 * Every run is kept (valid or not, ARCHITECTURE 10). [latest] = the newest record per unit, which is the selection
 * input: an invalid newest record gives no speed or score (ADR-071). [latestValid] = the last good run, for display only.
 */
class RoomBenchmarkRepository(
    db: MurmurDatabase,
    private val io: CoroutineDispatcher = Dispatchers.IO,
) : BenchmarkRepository {
    private val dao = db.benchmarks()

    override fun latest(id: ArtifactId): Flow<List<BenchmarkRecord>> =
        dao.forArtifact(id.value).map { rows -> rows.distinctBy { it.unit }.map { it.toRecord() } }

    override suspend fun save(record: BenchmarkRecord) = withContext(io) { dao.insert(record.toRow()) }

    override suspend fun latestValid(id: ArtifactId, unit: ComputeUnit): BenchmarkRecord? =
        withContext(io) { dao.latestValid(id.value, unit.name)?.toRecord() }
}
