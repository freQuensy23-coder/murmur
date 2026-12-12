package app.murmur.data.dataset

import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.ModelUse
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.Json

/** record.json of one dataset entry (schema_version 1); the bytes are stable for the same entry, so their hash says "changed". */
object DatasetRecord {
    const val SCHEMA_VERSION = 1

    class Audio(val extension: String, val bytes: ByteArray) {
        val sha256: String = SigV4.hex(SigV4.sha256(bytes))
        val contentType: String get() = when (extension) {
            "ogg" -> "audio/ogg"
            "m4a" -> "audio/mp4"
            "wav" -> "audio/wav"
            else -> "application/octet-stream"
        }
    }

    fun prefix(installId: String, uuid: String) = "v1/$installId/$uuid/"

    fun audioKey(installId: String, uuid: String, extension: String) = prefix(installId, uuid) + "audio.$extension"

    fun recordKey(installId: String, uuid: String) = prefix(installId, uuid) + "record.json"

    fun build(e: HistoryEntry, installId: String, appVersion: String, audio: Audio?): ByteArray {
        val uuid = requireNotNull(e.uuid) { "dataset entry without uuid" }
        val target = e.dataset?.target
        val obj = buildJsonObject {
            put("schema_version", SCHEMA_VERSION)
            put("entry_uuid", uuid)
            put("install_id", installId)
            put("app_version", appVersion)
            put("created_at", e.createdAt.toString())
            put("local_day", e.localDay.toString())
            put("language", e.language)
            put("status", e.status.name.lowercase())
            put("app", buildJsonObject { put("package", e.app.pkg); put("label", e.app.label) })
            put("asr", model(e.asr))
            put(
                "llm",
                e.cleanup?.let { c ->
                    buildJsonObject {
                        put("model", c.model?.modelId?.value)
                        put("artifact", c.model?.artifactId?.value)
                        put("unit", c.model?.unit?.name)
                        put("prompt_version", c.promptVersion)
                        put("outcome", c.outcome)
                        put("tone", c.tone)
                    }
                } ?: JsonNull,
            )
            put("raw_text", e.rawText)
            put("model_output", e.finalText)
            put("target_text", target ?: e.finalText)
            put("edited", target != null)
            put("revision", e.revision)
            put("context", e.context?.let { Json.parseToJsonElement(it.toJson()) } ?: JsonNull)
            put(
                "audio",
                audio?.let {
                    buildJsonObject {
                        put("key", audioKey(installId, uuid, it.extension))
                        put("codec", e.audio?.codec)
                        put("duration_ms", e.audio?.durationMs)
                        put("bytes", it.bytes.size)
                        put("sha256", it.sha256)
                    }
                } ?: JsonNull,
            )
        }
        return json.encodeToString(JsonObject.serializer(), obj).toByteArray(Charsets.UTF_8)
    }

    /** What decides "changed since the last upload": the record without the app version. */
    fun contentHash(e: HistoryEntry, installId: String, audio: Audio?): String = SigV4.hex(SigV4.sha256(build(e, installId, "", audio)))

    private fun model(m: ModelUse?): JsonElement = m?.let {
        buildJsonObject { put("model", it.modelId.value); put("artifact", it.artifactId.value); put("unit", it.unit.name) }
    } ?: JsonNull

    private val json = Json { prettyPrint = false }
}
