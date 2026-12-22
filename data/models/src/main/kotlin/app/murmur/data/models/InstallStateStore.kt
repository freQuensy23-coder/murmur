package app.murmur.data.models

import app.murmur.core.catalog.Artifact
import app.murmur.core.catalog.Catalog
import app.murmur.core.model.ArtifactId
import app.murmur.core.model.MurmurError
import app.murmur.core.store.InstallState
import app.murmur.core.store.ModelUpdate
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/**
 * Install state of every artifact in this process: rebuilt from disk at start (so it survives process death:
 * installed.json, .part lengths and pending jobs), then updated live by the download job. Artifacts that are simply
 * not installed have no entry (= [InstallState.NotInstalled]).
 */
class InstallStateStore(private val storage: ModelStorage) {
    private val _states = MutableStateFlow<Map<ArtifactId, InstallState>>(emptyMap())
    val states: StateFlow<Map<ArtifactId, InstallState>> = _states.asStateFlow()

    /** Every state change in order (the StateFlow conflates; notifications and tests need the sequence). */
    private val _transitions = MutableSharedFlow<Pair<ArtifactId, InstallState>>(
        extraBufferCapacity = 512, onBufferOverflow = BufferOverflow.DROP_OLDEST,
    )
    val transitions: SharedFlow<Pair<ArtifactId, InstallState>> = _transitions.asSharedFlow()

    fun get(id: ArtifactId): InstallState = _states.value[id] ?: InstallState.NotInstalled

    fun set(id: ArtifactId, state: InstallState) {
        var changed = false
        _states.update { m ->
            if (m[id] == state) m
            else {
                changed = true
                if (state == InstallState.NotInstalled) m - id else m + (id to state)
            }
        }
        if (changed) _transitions.tryEmit(id to state)
    }

    /**
     * Progress of a download: the state itself, or, while an installed artifact is being updated (its state is
     * Installed with an [InstallState.Installed.update]), the update's progress. The installed files stay usable.
     */
    fun setProgress(id: ArtifactId, state: InstallState) {
        val cur = get(id)
        val update = (cur as? InstallState.Installed)?.update
        if (cur is InstallState.Installed && update != null) set(id, cur.copy(update = update.copy(progress = state)))
        else set(id, state)
    }

    /**
     * State of [id] as the disk and the scheduler see it: installed.json -> Installed (with [InstallState.Installed.update]
     * when the catalog lists other files; a staged update shows as Queued with a pending job, else Paused); .part
     * bytes with a pending job -> Queued; .part bytes without one -> Paused(DownloadPaused) (the job is gone: app
     * update, force stop); nothing -> NotInstalled.
     */
    fun fromDisk(catalog: Catalog, id: ArtifactId, pendingWifiOnly: Boolean?): InstallState {
        val artifact = catalog.artifact(id)?.second
        storage.readMarker(id)?.let { m ->
            val progress = artifact?.let { a ->
                when {
                    !storage.updateRequested(id) -> null
                    pendingWifiOnly != null -> InstallState.Queued(pendingWifiOnly)
                    else -> InstallState.Paused(storage.staging.bytesDone(a), a.downloadBytes, MurmurError.DownloadPaused)
                }
            }
            return installed(m, artifact, progress)
        }
        if (artifact == null) return InstallState.NotInstalled
        if (pendingWifiOnly != null) return InstallState.Queued(pendingWifiOnly)
        val done = storage.bytesDone(artifact)
        return if (done > 0) InstallState.Paused(done, artifact.downloadBytes, MurmurError.DownloadPaused)
        else InstallState.NotInstalled
    }

    /**
     * Installed state of [m]: the hashes of the files really installed, and [ModelUpdate] when [a] (the catalog's
     * artifact; null = not known yet) lists other files. [progress] = the staged update's progress.
     */
    fun installed(m: InstalledMarker, a: Artifact?, progress: InstallState? = null): InstallState.Installed =
        InstallState.Installed(
            dir = storage.dir(ArtifactId(m.artifactId)).absolutePath,
            bytesOnDisk = m.bytesOnDisk,
            sha256 = m.knownSha256(),
            installedAtMs = m.installedAtMs,
            update = a?.takeIf { !m.isCurrent(it) }?.let { ModelUpdate(it.downloadBytes, progress) },
        )

    /** Rebuilds every entry that is not live in this process. [pending] = artifact -> wifiOnly of a scheduled job. */
    fun refresh(catalog: Catalog, pending: Map<ArtifactId, Boolean>, live: Set<ArtifactId> = emptySet()) {
        val ids = (storage.artifactDirs() + pending.keys).toSet()
        for (id in ids) if (id !in live) set(id, fromDisk(catalog, id, pending[id]))
        for (id in _states.value.keys - ids - live) set(id, InstallState.NotInstalled)
    }
}
