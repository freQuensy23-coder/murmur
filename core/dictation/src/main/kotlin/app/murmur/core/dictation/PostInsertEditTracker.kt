package app.murmur.core.dictation

import app.murmur.core.model.EntryId

data class WatchSession(
    val entryId: EntryId,
    val pkg: String,
    val insertedText: String,
    val prefixAnchor: String,
    val suffixAnchor: String,
    val startedAtMs: Long,
    val lastRecordedText: String? = null,
    val modelText: String = insertedText,
)

class PostInsertEditTracker(
    private val nowMs: () -> Long,
    private val windowMs: Long = WATCH_WINDOW_MS,
) {
    sealed interface Evaluation {
        data object Inactive : Evaluation
        data object Expired : Evaluation
        data object Cleared : Evaluation
        data object Unchanged : Evaluation
        data class Edited(val entryId: EntryId, val text: String, val atMs: Long) : Evaluation
    }

    @Volatile
    private var session: WatchSession? = null

    val activeSession: WatchSession? get() = session

    @Synchronized
    fun start(span: InsertedSpan) {
        if (span.insertedText.isBlank()) {
            session = null
            return
        }
        session = WatchSession(
            entryId = span.entryId,
            pkg = span.pkg,
            insertedText = span.insertedText,
            prefixAnchor = prefixAnchorOf(span.prefixAnchor),
            suffixAnchor = suffixAnchorOf(span.suffixAnchor),
            startedAtMs = span.insertedAtMs,
            modelText = span.modelText,
        )
    }

    @Synchronized
    fun cancel() {
        session = null
    }

    @Synchronized
    fun isWatchingPackage(pkg: String?): Boolean {
        val s = session ?: return false
        if (nowMs() - s.startedAtMs > windowMs) {
            session = null
            return false
        }
        return pkg != null && pkg == s.pkg
    }

    @Synchronized
    fun onPackageChanged(pkg: String?, ignoredPackages: Set<String> = emptySet()): Boolean {
        val s = session ?: return false
        if (pkg == null || pkg == s.pkg || pkg in ignoredPackages) return false
        session = null
        return true
    }

    @Synchronized
    fun evaluate(pkg: String, fullText: String?): Evaluation {
        val s = session ?: return Evaluation.Inactive
        val now = nowMs()
        if (now - s.startedAtMs > windowMs) {
            session = null
            return Evaluation.Expired
        }
        if (pkg != s.pkg) return Evaluation.Inactive
        if (fullText == null) return Evaluation.Unchanged
        if (fullText.isBlank()) {
            session = null
            return Evaluation.Cleared
        }
        val edited = extractEditedSpan(fullText, s.prefixAnchor, s.suffixAnchor, s.insertedText, s.modelText)
            ?: return Evaluation.Unchanged
        if (edited == s.lastRecordedText) return Evaluation.Unchanged
        session = s.copy(lastRecordedText = edited)
        return Evaluation.Edited(s.entryId, edited, now)
    }

    companion object {
        const val WATCH_WINDOW_MS = 60_000L
        const val DEBOUNCE_MS = 1_500L
        const val ANCHOR_CHARS = 32
        const val MAX_CAPTURED_CHARS = 4_000
        private val FALLBACK_ANCHOR_LENGTHS = intArrayOf(16, 8)
        private const val MIN_FALLBACK_ANCHOR_LEN = 4

        fun prefixAnchorOf(beforeCursor: String?): String = beforeCursor.orEmpty().takeLast(ANCHOR_CHARS)

        fun suffixAnchorOf(afterCursor: String?): String = afterCursor.orEmpty().take(ANCHOR_CHARS)

        fun extractEditedSpan(
            fullText: String,
            prefixAnchor: String,
            suffixAnchor: String,
            insertedText: String,
            modelText: String = insertedText,
        ): String? {
            if (fullText.isBlank()) return null
            val start = findStart(fullText, prefixAnchor) ?: return null
            val end = findEnd(fullText, suffixAnchor, start) ?: return null
            if (end <= start) return null
            val candidate = fullText.substring(start, end).trim()
            if (candidate.isBlank()) return null
            if (candidate == insertedText.trim() || candidate == modelText.trim()) return null
            if (candidate.length > MAX_CAPTURED_CHARS) return null
            return candidate
        }

        private fun findStart(fullText: String, prefixAnchor: String): Int? {
            if (prefixAnchor.isEmpty()) return 0
            fullText.indexOf(prefixAnchor).let { if (it >= 0) return it + prefixAnchor.length }
            for (len in FALLBACK_ANCHOR_LENGTHS) {
                if (prefixAnchor.length > len) {
                    val sub = prefixAnchor.takeLast(len)
                    if (sub.isNotBlank()) {
                        fullText.indexOf(sub).let { if (it >= 0) return it + sub.length }
                    }
                }
            }
            val trimmed = prefixAnchor.trimEnd()
            if (trimmed.length >= MIN_FALLBACK_ANCHOR_LEN && trimmed.length < prefixAnchor.length) {
                fullText.indexOf(trimmed).let { if (it >= 0) return it + trimmed.length }
            }
            return null
        }

        private fun findEnd(fullText: String, suffixAnchor: String, start: Int): Int? {
            if (suffixAnchor.isEmpty()) return fullText.length
            fullText.lastIndexOf(suffixAnchor).let { if (it >= start) return it }
            for (len in FALLBACK_ANCHOR_LENGTHS) {
                if (suffixAnchor.length > len) {
                    val sub = suffixAnchor.take(len)
                    if (sub.isNotBlank()) {
                        fullText.lastIndexOf(sub).let { if (it >= start) return it }
                    }
                }
            }
            val trimmed = suffixAnchor.trimStart()
            if (trimmed.length >= MIN_FALLBACK_ANCHOR_LEN && trimmed.length < suffixAnchor.length) {
                fullText.lastIndexOf(trimmed).let { if (it >= start) return it }
            }
            return null
        }
    }
}
