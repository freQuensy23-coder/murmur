package app.murmur.data.dataset

import app.murmur.core.store.AudioRef
import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.HistoryRepository
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.IOException
import kotlin.coroutines.cancellation.CancellationException

data class Credentials(val accessKeyId: String, val secret: String)

/**
 * Uploads every dataset entry that is new or changed since its last upload: audio first, record.json last, so a record
 * on the server implies its audio. Runs are serialised; a run with nothing changed makes no request.
 */
class DatasetUploader(
    private val history: HistoryRepository,
    private val credentials: suspend () -> Credentials?,
    private val installId: suspend () -> String,
    private val appVersion: String,
    private val readAudio: suspend (AudioRef) -> ByteArray?,
    private val client: (Credentials) -> ObjectPut,
    private val now: () -> Long = System::currentTimeMillis,
) {
    sealed interface Result {
        data object NoCredentials : Result
        data class Done(val uploaded: Int, val unchanged: Int, val failed: Int, val retry: Boolean) : Result
    }

    private val lock = Mutex()

    suspend fun run(): Result = lock.withLock {
        val creds = credentials() ?: return@withLock Result.NoCredentials
        val install = installId()
        val put = client(creds)
        var uploaded = 0
        var unchanged = 0
        var failed = 0
        var retry = false
        for (candidate in history.datasetEntries()) {
            val e = history.entry(candidate.id).first() ?: continue
            if (e.dataset == null) continue
            val uuid = e.uuid ?: continue
            try {
                val audio = audioOf(e)
                val hash = DatasetRecord.contentHash(e, install, audio)
                if (e.dataset?.uploadedHash == hash) {
                    unchanged++
                    continue
                }
                val live = history.entry(e.id).first()
                if (live?.dataset == null) continue
                if (audio != null) put.put(DatasetRecord.audioKey(install, uuid, audio.extension), audio.bytes, audio.contentType)
                put.put(DatasetRecord.recordKey(install, uuid), DatasetRecord.build(e, install, appVersion, audio), JSON)
                history.recordUpload(e.id, hash, now())
                uploaded++
            } catch (x: CancellationException) {
                throw x
            } catch (x: S3Exception) {
                failed++
                retry = retry || x.retryable
                history.recordUploadFailure(e.id, "s3_${x.status}")
            } catch (x: IOException) {
                failed++
                retry = true
                history.recordUploadFailure(e.id, "network")
            }
        }
        Result.Done(uploaded, unchanged, failed, retry)
    }

    private suspend fun audioOf(e: HistoryEntry): DatasetRecord.Audio? {
        val ref = e.audio ?: return null
        val bytes = readAudio(ref) ?: return null
        return DatasetRecord.Audio(extensionOf(ref.path), bytes)
    }

    companion object {
        const val JSON = "application/json"

        fun extensionOf(path: String): String =
            path.substringAfterLast('/').substringAfterLast('.', "").lowercase().takeIf { it.isNotEmpty() && it.all(Char::isLetterOrDigit) } ?: "bin"
    }
}
