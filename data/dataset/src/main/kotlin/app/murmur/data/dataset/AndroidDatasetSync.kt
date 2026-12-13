package app.murmur.data.dataset

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequest
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import app.murmur.core.model.MurmurClock
import app.murmur.core.model.SystemMurmurClock
import app.murmur.core.store.DatasetStatus
import app.murmur.core.store.DatasetSync
import app.murmur.core.store.HistoryRepository
import app.murmur.core.store.UploadState
import app.murmur.core.store.uploadState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.time.Duration
import java.time.Instant
import java.time.LocalDate
import java.time.LocalTime
import java.time.ZoneId
import java.util.concurrent.TimeUnit

/** The process that runs [DatasetWorker] (the Application of :main). */
interface DatasetHost {
    val datasetSync: AndroidDatasetSync?
}

/** Credentials, queue counts, the daily WorkManager job and the manual run (ADR-094). */
class AndroidDatasetSync(
    context: Context,
    private val history: HistoryRepository,
    private val clock: MurmurClock,
    private val scope: CoroutineScope,
    appVersion: String,
    val endpoint: String = ENDPOINT,
    val region: String = REGION,
    val bucket: String = BUCKET,
) : DatasetSync {
    private val app = context.applicationContext
    private val store = CredentialStore(app)
    private val work by lazy { WorkManager.getInstance(app) }
    private val _status = MutableStateFlow(DatasetStatus(endpoint, bucket))
    override val status: StateFlow<DatasetStatus> = _status.asStateFlow()

    val uploader = DatasetUploader(
        history = history,
        credentials = { withContext(Dispatchers.IO) { store.read() } },
        installId = ::installId,
        appVersion = appVersion,
        readAudio = { ref -> withContext(Dispatchers.IO) { File(ref.path).takeIf { it.isFile }?.readBytes() } },
        client = { c -> S3Client(endpoint, region, bucket, c.accessKeyId, c.secret) },
    )

    suspend fun installId(): String = withContext(Dispatchers.IO) { store.installId() }

    suspend fun runOnce(): DatasetUploader.Result {
        val r = uploader.run()
        if (r is DatasetUploader.Result.Done && r.uploaded > 0) withContext(Dispatchers.IO) { store.setLastUploadMs(clock.now().toEpochMilli()) }
        refreshCredentials()
        return r
    }

    fun start() {
        active = this
        scope.launch(Dispatchers.IO) { refreshCredentials() }
        scope.launch {
            history.entries().collect { list ->
                val marks = list.mapNotNull { it.dataset }
                _status.update { s ->
                    s.copy(
                        marked = marks.size,
                        queued = marks.count { it.uploadState == UploadState.QUEUED },
                        failed = marks.count { it.uploadState == UploadState.FAILED },
                    )
                }
            }
        }
        enqueueDaily(ExistingPeriodicWorkPolicy.KEEP)
    }

    fun rescheduleDaily() {
        enqueueDaily(ExistingPeriodicWorkPolicy.UPDATE)
    }

    private fun enqueueDaily(policy: ExistingPeriodicWorkPolicy) {
        scheduleDaily(policy, clock) { name, p, request ->
            work.enqueueUniquePeriodicWork(name, p, request)
        }
    }

    override fun uploadNow() {
        val now = OneTimeWorkRequestBuilder<DatasetWorker>()
            .setConstraints(network)
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, BACKOFF_MINUTES, TimeUnit.MINUTES)
            .addTag(NOW)
            .build()
        work.enqueueUniqueWork(NOW, ExistingWorkPolicy.REPLACE, now)
    }

    override suspend fun setCredentials(accessKeyId: String, secret: String) {
        withContext(Dispatchers.IO) { store.write(Credentials(accessKeyId, secret)) }
        refreshCredentials()
    }

    override suspend fun clearCredentials() {
        withContext(Dispatchers.IO) { store.clear() }
        refreshCredentials()
    }

    private suspend fun refreshCredentials() {
        val c = withContext(Dispatchers.IO) { store.read() }
        val last = withContext(Dispatchers.IO) { store.lastUploadMs() }
        _status.update { it.copy(accessKeyId = c?.accessKeyId, hasSecret = c != null, lastUploadMs = last) }
    }

    companion object {
        const val ENDPOINT = "https://s3.yane.gay"
        const val REGION = "garage"
        const val BUCKET = "murmur-dataset"
        const val DAILY = "dataset-upload-daily"
        const val NOW = "dataset-upload-now"
        const val FLEX_HOURS = 2L
        const val BACKOFF_MINUTES = 30L
        val DAILY_AT: LocalTime = LocalTime.of(23, 0)

        @Volatile
        internal var active: AndroidDatasetSync? = null

        private val network = Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build()

        fun delayToDailyRun(now: Instant, zone: ZoneId, at: LocalTime = DAILY_AT): Long {
            val today = LocalDate.ofInstant(now, zone)
            var next = today.atTime(at).atZone(zone).toInstant()
            if (!next.isAfter(now)) next = today.plusDays(1).atTime(at).atZone(zone).toInstant()
            return Duration.between(now, next).toMillis()
        }

        internal fun dailyWorkRequest(now: Instant, zone: ZoneId): PeriodicWorkRequest =
            PeriodicWorkRequestBuilder<DatasetWorker>(1, TimeUnit.DAYS, FLEX_HOURS, TimeUnit.HOURS)
                .setConstraints(network)
                .setInitialDelay(delayToDailyRun(now, zone), TimeUnit.MILLISECONDS)
                .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, BACKOFF_MINUTES, TimeUnit.MINUTES)
                .build()

        internal fun scheduleDaily(
            policy: ExistingPeriodicWorkPolicy,
            clock: MurmurClock,
            enqueue: (String, ExistingPeriodicWorkPolicy, PeriodicWorkRequest) -> Unit,
        ) {
            enqueue(DAILY, policy, dailyWorkRequest(clock.now(), clock.zone()))
        }

        fun rescheduleDaily(context: Context, clock: MurmurClock = SystemMurmurClock) {
            val wm = WorkManager.getInstance(context.applicationContext)
            scheduleDaily(ExistingPeriodicWorkPolicy.UPDATE, clock) { name, policy, request ->
                wm.enqueueUniquePeriodicWork(name, policy, request)
            }
        }
    }
}

class DatasetClockChangeReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Intent.ACTION_TIMEZONE_CHANGED && intent.action != Intent.ACTION_TIME_CHANGED) return
        val sync = AndroidDatasetSync.active ?: (context.applicationContext as? DatasetHost)?.datasetSync
        if (sync != null) {
            sync.rescheduleDaily()
        } else {
            AndroidDatasetSync.rescheduleDaily(context.applicationContext)
        }
    }
}

class DatasetWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {
    override suspend fun doWork(): Result {
        val host = applicationContext as? DatasetHost ?: return Result.failure()
        val sync = host.datasetSync ?: return Result.success()
        return when (val r = sync.runOnce()) {
            DatasetUploader.Result.NoCredentials -> Result.success()
            is DatasetUploader.Result.Done -> if (r.failed > 0 && r.retry && runAttemptCount < MAX_ATTEMPTS) Result.retry() else Result.success()
        }
    }

    private companion object {
        const val MAX_ATTEMPTS = 8
    }
}
