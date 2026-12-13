package app.murmur.core.dictation

import app.murmur.core.model.EntryId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PostInsertEditTrackerTest {
    private var now = 1_000L
    private val tracker = PostInsertEditTracker(nowMs = { now })

    @Test
    fun extractsInPlaceWordFixWithoutAnchors() {
        val edited = PostInsertEditTracker.extractEditedSpan(
            fullText = "Да, созвон в понедельник в 10:00 подходит.",
            prefixAnchor = "",
            suffixAnchor = "",
            insertedText = "Да, созвон в понедельник в 10 подходит",
        )
        assertEquals("Да, созвон в понедельник в 10:00 подходит.", edited)
    }

    @Test
    fun extractsEditedSpanBetweenPrefixAndSuffixAnchors() {
        val edited = PostInsertEditTracker.extractEditedSpan(
            fullText = "Привет, Дима! Да, созвон в 10:00 подходит. До встречи!",
            prefixAnchor = "Привет, Дима! ",
            suffixAnchor = " До встречи!",
            insertedText = "Да, созвон в 10 подходит.",
        )
        assertEquals("Да, созвон в 10:00 подходит.", edited)
    }

    @Test
    fun fallsBackToShorterAnchorsOnMinorBoundaryEdits() {
        val prefix = "Hi team, please review this draft: "
        val suffix = " -- thanks for checking quickly!"
        val edited = PostInsertEditTracker.extractEditedSpan(
            fullText = "Hello team, review this draft: Ship it at 10:30 -- thanks for checking asap",
            prefixAnchor = PostInsertEditTracker.prefixAnchorOf(prefix),
            suffixAnchor = PostInsertEditTracker.suffixAnchorOf(suffix),
            insertedText = "Ship it at 10",
        )
        assertEquals("Ship it at 10:30", edited)
    }

    @Test
    fun ignoresUnchangedBlankClearedAndOverLimitText() {
        assertNull(PostInsertEditTracker.extractEditedSpan("   ", "", "", "Hello"))
        assertNull(PostInsertEditTracker.extractEditedSpan("Hello", "", "", "Hello"))
        assertNull(
            PostInsertEditTracker.extractEditedSpan(
                fullText = "Ок, привет мир",
                prefixAnchor = "Ок, ",
                suffixAnchor = "",
                insertedText = "привет мир",
                modelText = "Привет мир",
            ),
        )
        val tooLong = "a".repeat(PostInsertEditTracker.MAX_CAPTURED_CHARS + 1)
        assertNull(PostInsertEditTracker.extractEditedSpan(tooLong, "", "", "short"))
    }

    @Test
    fun tracksSequentialEditsDedupesAndStopsOnClearedField() {
        tracker.start(InsertedSpan(EntryId(7), "org.telegram.messenger", "hello wrld", "", "", now))
        assertTrue(tracker.isWatchingPackage("org.telegram.messenger"))

        now = 3_000L
        assertEquals(
            PostInsertEditTracker.Evaluation.Edited(EntryId(7), "hello world", 3_000L),
            tracker.evaluate("org.telegram.messenger", "hello world"),
        )
        now = 4_500L
        assertEquals(
            PostInsertEditTracker.Evaluation.Unchanged,
            tracker.evaluate("org.telegram.messenger", "hello world"),
        )
        now = 6_000L
        assertEquals(
            PostInsertEditTracker.Evaluation.Edited(EntryId(7), "hello world!", 6_000L),
            tracker.evaluate("org.telegram.messenger", "hello world!"),
        )
        now = 8_000L
        assertEquals(
            PostInsertEditTracker.Evaluation.Cleared,
            tracker.evaluate("org.telegram.messenger", "   "),
        )
        assertNull(tracker.activeSession)
        assertEquals(
            PostInsertEditTracker.Evaluation.Inactive,
            tracker.evaluate("org.telegram.messenger", "new message"),
        )
    }

    @Test
    fun expiresAfterWindowAndCancelsOnAppSwitchOrCancel() {
        tracker.start(InsertedSpan(EntryId(1), "com.app.a", "one", "", "", now))
        now += PostInsertEditTracker.WATCH_WINDOW_MS + 1
        assertEquals(PostInsertEditTracker.Evaluation.Expired, tracker.evaluate("com.app.a", "two"))
        assertNull(tracker.activeSession)

        tracker.start(InsertedSpan(EntryId(2), "com.app.a", "one", "", "", now))
        assertFalse(tracker.onPackageChanged("com.app.a"))
        assertFalse(tracker.onPackageChanged("com.android.systemui", setOf("com.android.systemui")))
        assertTrue(tracker.onPackageChanged("com.app.b"))
        assertNull(tracker.activeSession)

        tracker.start(InsertedSpan(EntryId(3), "com.app.a", "one", "", "", now))
        tracker.cancel()
        assertNull(tracker.activeSession)
    }
}
