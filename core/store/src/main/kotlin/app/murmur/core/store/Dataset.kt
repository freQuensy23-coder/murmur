package app.murmur.core.store

import kotlinx.coroutines.flow.StateFlow

/** The owner's dataset upload (ADR-094): credentials, queue counts and a manual run. */
interface DatasetSync {
    val status: StateFlow<DatasetStatus>
    suspend fun setCredentials(accessKeyId: String, secret: String)
    suspend fun clearCredentials()
    fun uploadNow()
}

data class DatasetStatus(
    val endpoint: String,
    val bucket: String,
    val accessKeyId: String? = null,
    val hasSecret: Boolean = false,
    val marked: Int = 0,
    val queued: Int = 0,
    val failed: Int = 0,
    val lastUploadMs: Long? = null,
) {
    val hasCredentials: Boolean get() = !accessKeyId.isNullOrBlank() && hasSecret
}

enum class UploadState { QUEUED, UPLOADED, FAILED }

val DatasetMark.uploadState: UploadState
    get() = when {
        uploadError != null -> UploadState.FAILED
        uploadedHash != null -> UploadState.UPLOADED
        else -> UploadState.QUEUED
    }
