package app.murmur.core.prompt

import app.murmur.core.context.CtxV2
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Kotlin port of prompts/guard.py (GUARD_VERSION guard.v3.0). Same steps in the same order, same reason codes; the
 * contract is every case of prompts/tests/test_guard.py (exported to goldens/guard.json by make_goldens.py).
 *
 * Nothing here judges or rejects the model's text: precheck skips the LLM only on silence or hesitation sounds,
 * repair strips chat-template control strings and a complete think block, and an empty answer falls back to the
 * transcript (guard.py docstring).
 *
 * Regexes keep the Python patterns; `\s` is spelled out as an explicit class ([Py.S]) so that the host JVM and
 * Android's ICU regex both match Python's meaning. Word tokenising is a hand-written code-point loop.
 */
class GuardPyPort : OutputGuard {
    override val fillers: Set<String> get() = FILLERS

    override fun precheck(transcript: String): Precheck {
        val t = Py.strip(Normalizer.normalize(transcript, Normalizer.Form.NFC))
        val bare = Py.strip(t, " .,!?…-—\"'«»()[]")
        if (content(words(bare)).isEmpty()) return Precheck(true, "", if (bare.isNotEmpty()) "filler_only" else "empty")
        return Precheck(false, t, "ok")
    }

    /** guard.fallback_text: the raw transcript, first letter capitalised unless search/address/code or mid-sentence. */
    fun fallbackText(transcript: String, ctx: CtxV2?): String {
        var t = Py.strip(transcript)
        val cat = ctx?.app?.category
        val before = Py.rstrip(ctx?.field?.beforeCursor ?: "")
        val mid = before.isNotEmpty() && !".!?…:\n".contains(Py.last(before))
        if (t.isNotEmpty() && cat != "search" && cat != "address" && cat != "code" && !mid) t = Py.upperFirst(t)
        return t
    }

    /** guard.repair: model-protocol cleanup only; [transcript] and [ctx] are unused (kept for the call signature). */
    @Suppress("UNUSED_PARAMETER")
    fun repair(output: String, transcript: String, ctx: CtxV2?): String =
        Py.strip(CHAT_TOKENS.matcher(THINK.matcher(output).replaceAll("")).replaceAll(""))

    override fun guard(transcript: String, output: String, ctx: CtxV2?): GuardVerdict {
        val pre = precheck(transcript)
        if (pre.skip) return GuardVerdict("", GuardAction.EMPTY, pre.reason)
        val tr = pre.transcript
        val o = repair(output, tr, ctx)
        if (o.isEmpty()) return GuardVerdict(fallbackText(tr, ctx), GuardAction.FALLBACK, "R1_empty")
        return GuardVerdict(o, GuardAction.ACCEPT, if (o == Py.strip(output)) "ok" else "repaired")
    }

    // ------------------------------------------------------------ helpers (guard.py names)
    /** _WORD.findall: `[\w]+(?:[-'’][\w]+)*`. */
    internal fun wordTokens(s: String): List<String> {
        val c = Py.cps(s)
        val out = ArrayList<String>()
        var k = 0
        while (k < c.size) {
            if (!Py.isWord(c[k])) { k++; continue }
            val start = k
            while (k < c.size && Py.isWord(c[k])) k++
            while (k + 1 < c.size && (c[k] == '-'.code || c[k] == '\''.code || c[k] == '’'.code) && Py.isWord(c[k + 1])) {
                k++
                while (k < c.size && Py.isWord(c[k])) k++
            }
            out.add(Py.str(c, start, k))
        }
        return out
    }

    /** _words: casefolded tokens, ё -> е. */
    internal fun words(s: String): List<String> = wordTokens(s).map { Py.casefold(it).replace('ё', 'е') }

    private fun content(ws: List<String>): List<String> = ws.filter { it !in FILLERS }

    companion object {
        const val GUARD_VERSION = "guard.v3.0"

        val FILLERS: Set<String> = """э ээ эээ э-э э-э-э м мм ммм м-м хм гм а-а ну эм ам
um uh uhm uh-huh erm er hmm hm mm mmm ah eh""".split(' ', '\n').filter { it.isNotEmpty() }.toSet()

        private const val S = "[" + Py.S + "]"
        private val THINK = Pattern.compile("<think>.*?</think>$S*", Pattern.DOTALL)
        private val CHAT_TOKENS = Pattern.compile("<\\|[a-z_]+\\|>|<\\|im_end\\|>|<\\|endoftext\\|>")
    }
}
