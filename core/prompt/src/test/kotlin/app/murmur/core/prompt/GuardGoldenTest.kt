package app.murmur.core.prompt

import app.murmur.core.prompt.Goldens.str
import app.murmur.core.prompt.Goldens.strings
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * goldens/guard.json: every call prompts/tests/test_guard.py makes (recorded while the Python suite runs; ctx v1
 * dicts restated as the ctx v2 the phone sends, with the Python verdict checked to be unchanged), the guard calls
 * of test_render_v2.py, and guard/precheck over the eval rows with typical model outputs.
 */
class GuardGoldenTest {
    private val g = GuardPyPort()
    private val golden = Goldens.json("guard.json")

    private fun verdict(o: JsonObject) = Triple(o.str("text"), o.str("action")!!.uppercase(), o.str("reason"))
    private fun GuardVerdict.triple() = Triple(text, action.name, reason)
    private fun precheckOf(o: JsonObject) = Precheck(o.getValue("skip").jsonPrimitive.boolean, o.str("transcript")!!, o.str("reason")!!)

    @Test
    fun versionAndFillers() {
        assertEquals(golden.str("guard_version"), GuardPyPort.GUARD_VERSION)
        assertEquals(golden.getValue("fillers").strings().toSet(), g.fillers)
    }

    @Test
    fun everyTestGuardCaseIsIdentical() {
        val c = Goldens.Collector("test_guard.py cases")
        val fns = HashSet<String>()
        for ((n, e) in golden.getValue("test_guard").jsonArray.withIndex()) {
            val o = e.jsonObject
            val a = o.getValue("args").jsonObject
            val fn = o.str("fn")!!
            fns += fn
            val ctx = Goldens.ctx(a["ctx"])
            val label = "#$n $fn ${a.str("transcript") ?: a.str("s") ?: a.str("term")}"
            val r = o.getValue("result")
            when (fn) {
                "precheck" -> c.check(label, precheckOf(r.jsonObject), g.precheck(a.str("transcript")!!))
                "guard" -> c.check(label, verdict(r.jsonObject), g.guard(a.str("transcript")!!, a.str("output")!!, ctx).triple())
                "repair" -> c.check(label, r.jsonPrimitive.content, g.repair(a.str("output")!!, a.str("transcript")!!, ctx))
                "fallback_text" -> c.check(label, r.jsonPrimitive.content, g.fallbackText(a.str("transcript")!!, ctx))
                else -> error("unknown fn $fn")
            }
        }
        c.done()
        assertEquals(setOf("precheck", "guard", "repair", "fallback_text"), fns)
        assertTrue("all cases of the Python suite, got ${c.checked}", c.checked >= 60)
    }

    @Test
    fun testRenderV2GuardCalls() {
        val c = Goldens.Collector("test_render_v2.py guard calls")
        for (e in golden.getValue("test_render_v2").jsonArray) {
            val o = e.jsonObject
            val a = o.getValue("args").jsonObject
            val ctx = Goldens.ctx(a["ctx"])
            when (o.str("fn")) {
                "guard" -> c.check("guard", verdict(o.getValue("result").jsonObject),
                    g.guard(a.str("transcript")!!, a.str("output")!!, ctx).triple())
                else -> error("unknown fn ${o["fn"]}")
            }
        }
        c.done()
        assertEquals(1, c.checked)
    }

    /** Helpers on inputs aimed at the Kotlin/Python differences (tokenising, folding, Unicode classes, regex corners). */
    @Test
    fun helperUnits() {
        val u = golden.getValue("units").jsonObject
        val c = Goldens.Collector("guard helper units")
        for (e in u.getValue("words").jsonArray) e.jsonObject.let {
            c.check("words ${it.str("s")}", it.getValue("result").strings(), g.words(it.str("s")!!))
        }
        for (e in u.getValue("repair").jsonArray) e.jsonObject.let {
            c.check("repair ${Goldens.escape(it.str("output")!!)} / ${it.str("transcript")}", it.str("result"),
                g.repair(it.str("output")!!, it.str("transcript")!!, null))
        }
        for (e in u.getValue("precheck").jsonArray) e.jsonObject.let {
            c.check("precheck ${Goldens.escape(it.str("transcript")!!)}", precheckOf(it.getValue("result").jsonObject),
                g.precheck(it.str("transcript")!!))
        }
        for (e in u.getValue("fallback_text").jsonArray) e.jsonObject.let {
            c.check("fallback_text ${it.str("transcript")} ${it["ctx"]}", it.str("result"),
                g.fallbackText(it.str("transcript")!!, Goldens.ctx(it["ctx"])))
        }
        for (e in u.getValue("guard").jsonArray) e.jsonObject.let {
            c.check("guard ${Goldens.escape(it.str("transcript")!!)} -> ${Goldens.escape(it.str("output")!!)}",
                verdict(it.getValue("result").jsonObject), g.guard(it.str("transcript")!!, it.str("output")!!, Goldens.ctx(it["ctx"])).triple())
        }
        c.done()
        assertTrue(c.checked >= 300)
    }

    @Test
    fun evalRowsPrecheck() {
        val c = Goldens.Collector("eval precheck")
        for (e in golden.getValue("eval_precheck").jsonArray) {
            val o = e.jsonObject
            c.check(o.str("case")!!, precheckOf(o.getValue("result").jsonObject), g.precheck(o.str("transcript")!!))
        }
        c.done()
    }

    @Test
    fun evalRowsGuard() {
        val c = Goldens.Collector("eval guard")
        val reasons = HashSet<String>()
        for (e in golden.getValue("eval_guard").jsonArray) {
            val o = e.jsonObject
            val case = Goldens.byId.getValue(o.str("case")!!)
            val want = verdict(o.getValue("result").jsonObject)
            reasons += want.third!!
            try {
                c.check("${case.id} «${Goldens.escape(o.str("output")!!.take(60))}»", want,
                    g.guard(case.transcript, o.str("output")!!, case.ctx).triple())
            } catch (t: Throwable) {
                c.error(case.id, t)
            }
        }
        c.done()
        assertTrue(c.checked >= 1000)
        assertEquals(setOf("R1_empty", "ok", "repaired"), reasons)
    }

    @Test
    fun acceptsModelOutputsDirectlyAndFallsBackOnlyOnEmpty() {
        assertEquals(
            GuardVerdict("GPT-5.6 Luna", GuardAction.ACCEPT, "ok"),
            g.guard("джипити пять шесть луна", "GPT-5.6 Luna", null),
        )
        assertEquals(
            // Only the think block goes; the fence is what the model wrote and stays.
            GuardVerdict("```\nGPT-5.6 Luna\n```", GuardAction.ACCEPT, "repaired"),
            g.guard("джипити пять шесть луна", "<think>hmm</think>\n```\nGPT-5.6 Luna\n```", null),
        )
        assertEquals(
            GuardVerdict("Джипити пять шесть луна", GuardAction.FALLBACK, "R1_empty"),
            g.guard("джипити пять шесть луна", "<think>only thinking</think>", null),
        )
        // A phrase that used to count as an ASR hallucination is passed on as spoken.
        assertEquals(Precheck(false, "Продолжение следует...", "ok"), g.precheck("Продолжение следует..."))
    }
}
