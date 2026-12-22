package app.murmur.data.db

import app.murmur.core.model.ArtifactId
import app.murmur.core.model.ComputeUnit
import app.murmur.core.store.BenchmarkRecord
import app.murmur.core.store.BenchmarkResultData
import org.junit.Assert.assertEquals
import org.junit.Test

/** BenchmarkRecord <-> BenchmarkRow, including the notes column of schema 2 (ADR-080). */
class BenchmarkRowMappingTest {
    private val record = BenchmarkRecord(
        ArtifactId("lfm3-1.7b@q4_0"), ComputeUnit.GPU, "0.1.0", "fp", 3_000,
        BenchmarkResultData.Llm(40.9, 2_597.0, 310.0, 1_300.0, 2_100, 1_160, "GPU", 0.97),
        notes = mapOf("thermal.before" to "0", "thermal.after" to "1", "wall.ms" to "14500"),
    )

    @Test
    fun notesSurviveTheRow() {
        val row = record.toRow()
        assertEquals(record, row.toRecord())
        assertEquals(record.copy(notes = emptyMap()), record.copy(notes = emptyMap()).toRow().toRecord())
    }

    @Test
    fun aRowWrittenBeforeSchemaTwoReadsAsNoNotes() {
        // The auto-migration fills the column with its default.
        assertEquals(emptyMap<String, String>(), record.toRow().copy(notes = "{}").toRecord().notes)
    }

    @Test
    fun anLlmRowFromBeforeTheGuardRemovalStillLoads() {
        // v0.2.4 wrote the fixed case's guard action and reason, and could mark a record "guard_fallback".
        val old = record.toRow().copy(
            valid = false,
            invalidReason = "guard_fallback",
            result = """{"type":"llm","decodeTps":40.9,"prefillTps":2597.0,"ttftMs":310.0,"e2eMs":1300.0,""" +
                """"loadMsCold":2100,"peakMemMb":1160,"ranOn":"GPU","unitShare":0.97,"guardAction":"fallback",""" +
                """"stopReason":0,"valid":false,"invalidReason":"guard_fallback"}""",
            notes = """{"llm.guard.reason":"R4_loop"}""",
        )
        val r = old.toRecord()
        assertEquals(
            BenchmarkResultData.Llm(40.9, 2_597.0, 310.0, 1_300.0, 2_100, 1_160, "GPU", 0.97, valid = false, invalidReason = "guard_fallback"),
            r.result,
        )
        assertEquals(mapOf("llm.guard.reason" to "R4_loop"), r.notes)
    }
}
