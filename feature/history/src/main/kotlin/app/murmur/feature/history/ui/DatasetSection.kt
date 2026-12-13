package app.murmur.feature.history.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.murmur.core.store.EntryContext
import app.murmur.core.store.TargetSource
import app.murmur.core.store.UploadState
import app.murmur.core.store.uploadState
import app.murmur.feature.history.DetailUiState
import app.murmur.feature.history.R
import app.murmur.ui.design.MurmurIcons
import app.murmur.ui.design.MurmurShapes
import app.murmur.ui.design.MurmurTheme
import app.murmur.ui.design.components.ButtonSize
import app.murmur.ui.design.components.ButtonStyle
import app.murmur.ui.design.components.MurmurButton
import app.murmur.ui.design.components.MurmurSwitch
import app.murmur.ui.design.components.Overline
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import java.time.Instant
import java.time.LocalDateTime
import java.time.ZoneId

/** "Add to dataset" switch, the upload status and, for a dataset entry, the expected text with "Edit text". */
@Composable
internal fun DatasetSection(s: DetailUiState, onToggle: (Boolean) -> Unit, onSaveTarget: (String) -> Unit) {
    val c = MurmurTheme.colors
    val t = MurmurTheme.type
    val entry = s.entry ?: return
    val mark = entry.dataset
    val formats = rememberHistoryFormats()
    Column(Modifier.fillMaxWidth().padding(start = 20.dp, end = 20.dp, top = 24.dp)) {
        Overline(stringResource(R.string.hist_dataset_section), Modifier.padding(bottom = 4.dp))
        Row(
            Modifier
                .fillMaxWidth()
                .clickable(role = Role.Switch) { onToggle(mark == null) }
                .heightIn(min = 56.dp)
                .padding(vertical = 8.dp)
                .testTag(HistoryTags.DATASET_TOGGLE),
            horizontalArrangement = Arrangement.spacedBy(14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(MurmurIcons.storage, null, tint = c.ink2, modifier = Modifier.size(22.dp))
            Column(Modifier.weight(1f)) {
                Text(stringResource(R.string.hist_dataset), style = t.rowTitle, color = c.ink)
                val sub = when (mark?.uploadState) {
                    null -> stringResource(R.string.hist_dataset_off_sub)
                    UploadState.QUEUED -> stringResource(R.string.hist_dataset_queued)
                    UploadState.FAILED -> stringResource(R.string.hist_dataset_failed)
                    UploadState.UPLOADED -> stringResource(
                        R.string.hist_dataset_uploaded,
                        mark.uploadedAtMs?.let { ms ->
                            val at = LocalDateTime.ofInstant(Instant.ofEpochMilli(ms), ZoneId.systemDefault())
                            stringResource(R.string.hist_date_at_time, formats.dayShort(at.toLocalDate()), formats.time(at))
                        }.orEmpty(),
                    )
                }
                Text(sub, style = t.rowSub, color = if (mark?.uploadState == UploadState.FAILED) c.err else c.ink3,
                    modifier = Modifier.padding(top = 2.dp).testTag(HistoryTags.UPLOAD_STATUS))
            }
            MurmurSwitch(mark != null, null)
        }
        if (mark != null) {
            TargetEditor(s, onSaveTarget)
        } else {
            s.detectedEdit?.let { detected ->
                Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
                    Text(stringResource(R.string.hist_detected_edit), style = t.caption, color = c.ink3)
                    Text(detected, style = t.body, color = c.ink, modifier = Modifier.padding(top = 4.dp).testTag(HistoryTags.DETECTED_EDIT))
                }
            }
        }
    }
}

@Composable
private fun TargetEditor(s: DetailUiState, onSave: (String) -> Unit) {
    val c = MurmurTheme.colors
    val t = MurmurTheme.type
    val labelRes = when (s.targetSource) {
        TargetSource.MANUAL -> R.string.hist_target_edited
        TargetSource.DETECTED -> R.string.hist_target_detected
        TargetSource.MODEL -> R.string.hist_target
    }
    var editing by rememberSaveable(s.id) { mutableStateOf(false) }
    var draft by rememberSaveable(s.id) { mutableStateOf("") }
    Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                stringResource(labelRes),
                style = t.body, color = c.ink3, modifier = Modifier.weight(1f).testTag(HistoryTags.TARGET_LABEL),
            )
            if (!editing) {
                MurmurButton(
                    stringResource(R.string.hist_edit_text), { draft = s.target; editing = true },
                    style = ButtonStyle.Text, size = ButtonSize.Small, modifier = Modifier.testTag(HistoryTags.EDIT_TARGET),
                )
            }
        }
        if (editing) {
            val label = stringResource(R.string.hist_target)
            BasicTextField(
                value = draft,
                onValueChange = { draft = it },
                textStyle = t.bodyLg.copy(color = c.ink),
                cursorBrush = SolidColor(c.accent),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp)
                    .clip(MurmurShapes.md)
                    .background(c.surface)
                    .border(2.dp, c.ink, MurmurShapes.md)
                    .padding(12.dp)
                    .heightIn(min = 72.dp)
                    .semantics { contentDescription = label }
                    .testTag(HistoryTags.TARGET_FIELD),
            )
            Row(Modifier.fillMaxWidth().padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End)) {
                MurmurButton(stringResource(R.string.hist_cancel), { editing = false }, style = ButtonStyle.Text, size = ButtonSize.Small)
                MurmurButton(
                    stringResource(R.string.hist_save), { onSave(draft); editing = false },
                    size = ButtonSize.Small, modifier = Modifier.testTag(HistoryTags.TARGET_SAVE),
                )
            }
        } else {
            Text(s.target, style = t.bodyLg, color = c.ink, modifier = Modifier.padding(top = 4.dp).testTag(HistoryTags.TARGET_TEXT))
            val detected = s.detectedEdit
            if (s.targetSource == TargetSource.MANUAL && detected != null && detected != s.target) {
                Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
                    Text(stringResource(R.string.hist_detected_edit), style = t.caption, color = c.ink3)
                    Text(detected, style = t.body, color = c.ink2, modifier = Modifier.padding(top = 2.dp).testTag(HistoryTags.DETECTED_EDIT))
                }
            }
        }
    }
}

/** The stored context, collapsed by default: app, field, OCR lines, terms and the prompt version. */
@Composable
internal fun StoredContext(context: EntryContext) {
    val c = MurmurTheme.colors
    val t = MurmurTheme.type
    var open by rememberSaveable { mutableStateOf(false) }
    val rows = contextRows(context)
    Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
        Row(
            Modifier
                .fillMaxWidth()
                .clickable(role = Role.Button) { open = !open }
                .heightIn(min = 48.dp)
                .testTag(HistoryTags.CONTEXT_TOGGLE),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(stringResource(R.string.hist_ctx_stored), style = t.body, color = c.accentInk, modifier = Modifier.weight(1f))
            Icon(if (open) MurmurIcons.chevD else MurmurIcons.chevR, null, tint = c.ink3, modifier = Modifier.size(18.dp))
        }
        AnimatedVisibility(open) {
            Column(Modifier.fillMaxWidth().testTag(HistoryTags.CONTEXT_DETAILS), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                for ((label, value) in rows) {
                    Column {
                        Text(stringResource(label), style = t.caption, color = c.ink3)
                        Text(value, style = t.body.copy(fontSize = 13.sp), color = c.ink, modifier = Modifier.padding(top = 2.dp))
                    }
                }
            }
        }
    }
}

private fun contextRows(context: EntryContext): List<Pair<Int, String>> {
    val ctx = context.ctx
    val out = ArrayList<Pair<Int, String>>()
    val app = ctx?.obj("app")
    listOfNotNull(app?.str("label"), app?.str("package")?.let { "($it)" }, app?.str("category")?.let { "· $it" })
        .joinToString(" ").takeIf { it.isNotBlank() }?.let { out += R.string.hist_ctx_app to it }
    val field = ctx?.obj("field")
    listOfNotNull(field?.str("kind"), field?.str("input_type_variation"), field?.str("hint")?.let { "«$it»" })
        .joinToString(" · ").takeIf { it.isNotBlank() }?.let { out += R.string.hist_ctx_field to it }
    field?.str("before_cursor")?.takeIf { it.isNotBlank() }?.let { out += R.string.hist_ctx_before to it }
    val lines = (ctx?.obj("screen")?.get("lines") as? JsonArray).orEmpty().mapNotNull { (it as? JsonObject)?.str("text") }
    if (lines.isNotEmpty()) out += R.string.hist_ctx_ocr to lines.joinToString("\n")
    if (context.terms.isNotEmpty()) out += R.string.hist_ctx_terms to context.terms.joinToString("; ")
    ctx?.obj("privacy")?.let { p -> listOfNotNull(p.str("level"), p.str("reason")).joinToString(" · ") }
        ?.takeIf { it.isNotBlank() }?.let { out += R.string.hist_ctx_privacy to it }
    context.promptVersion?.let { out += R.string.hist_ctx_prompt to it }
    context.rendered?.let { out += R.string.hist_ctx_rendered to it }
    return out
}

private fun JsonObject.obj(key: String): JsonObject? = get(key) as? JsonObject
private fun JsonObject.str(key: String): String? = (get(key) as? JsonPrimitive)?.contentOrNull?.takeIf { it.isNotBlank() }
