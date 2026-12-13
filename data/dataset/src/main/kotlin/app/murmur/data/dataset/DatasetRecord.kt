package app.murmur.data.dataset

import app.murmur.core.store.HistoryEntry
import app.murmur.core.store.ModelUse
import app.murmur.core.store.TextEdit
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.addJsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import java.time.Instant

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
        val manualTarget = e.dataset?.target
        val versions = versionsOf(e)
        val obj = buildJsonObject {
            put("schema_version", SCHEMA_VERSION)
            put("entry_uuid", uuid)
            put("install_id", installId)
            put("app_version", appVersion)
            put("created_at", e.createdAt.toString())
            put("local_day", e.localDay.toString())
            put("language", e.language)
            put("status", e.status.name.lowercase())
            put(
                "app",
                buildJsonObject {
                    put("package", e.app.pkg)
                    put("label", e.app.label)
                    put("conversation", e.app.conversation)
                },
            )
            put("insert_method", e.insertMethod?.name?.lowercase())
            put("failure_code", e.failureCode)
            put(
                "timings",
                buildJsonObject {
                    put("record_ms", e.timings.recordMs)
                    put("speech_ms", e.timings.speechMs)
                    put("stop_to_done_ms", e.timings.stopToDoneMs)
                    put("asr_tail_ms", e.timings.asrTailMs)
                    put("llm_ms", e.timings.llmMs)
                    put("ocr_ms", e.timings.ocrMs)
                },
            )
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
            put("detected_edit", e.detectedEdit)
            put("detected_edit_at", e.detectedEditAtMs?.let { Instant.ofEpochMilli(it).toString() })
            put("manual_target", manualTarget)
            put("manual_edited_at", e.dataset?.manualEditedAtMs?.let { Instant.ofEpochMilli(it).toString() })
            put("target_text", e.effectiveTarget)
            put("target_source", e.targetSource.name.lowercase())
            put("edited", manualTarget != null || e.detectedEdit != null)
            put("edited_manual", manualTarget != null)
            put("edited_detected", e.detectedEdit != null)
            putJsonArray("versions") {
                for (v in versions) {
                    addJsonObject {
                        put("source", v.source)
                        put("text", v.text)
                        put("at_ms", v.atMs)
                    }
                }
            }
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

    private fun versionsOf(e: HistoryEntry): List<TextEdit> {
        if (e.editHistory.isNotEmpty()) return e.editHistory
        val createdMs = e.createdAt.toEpochMilli()
        return buildList {
            if (e.rawText != null) add(TextEdit(TextEdit.ASR, e.rawText!!, createdMs))
            if (e.finalText != null) add(TextEdit(TextEdit.MODEL, e.finalText!!, createdMs))
            if (e.detectedEdit != null) add(TextEdit(TextEdit.FIELD_AUTO, e.detectedEdit!!, e.detectedEditAtMs ?: createdMs))
            val manual = e.dataset?.target
            if (manual != null) add(TextEdit(TextEdit.HISTORY_MANUAL, manual, e.dataset?.manualEditedAtMs ?: createdMs))
        }
    }

    private fun model(m: ModelUse?): JsonElement = m?.let {
        buildJsonObject { put("model", it.modelId.value); put("artifact", it.artifactId.value); put("unit", it.unit.name) }
    } ?: JsonNull

    private val json = Json { prettyPrint = false }
}
