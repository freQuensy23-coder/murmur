package app.murmur.core.prompt

import app.murmur.core.context.CtxV2
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Kotlin port of prompts/guard.py (GUARD_VERSION guard.v2.0). Same rules in the same order, same reason codes; the
 * contract is every case of prompts/tests/test_guard.py (exported to goldens/guard.json by make_goldens.py).
 *
 * Regexes keep the Python patterns; `\w`, `\s` and `\S` are spelled out as explicit classes ([Py.W], [Py.S]) so
 * that the host JVM and Android's ICU regex both match Python's meaning, and `.` excludes only "\n" (UNIX_LINES, as in
 * Python). re.I is not the engine's CASE_INSENSITIVE: [Py.ignoreCase] writes each letter as the class of characters
 * sre equates with it. Word tokenising is a hand-written code-point loop.
 */
class GuardPyPort : OutputGuard {
    override val fillers: Set<String> get() = FILLERS

    override fun precheck(transcript: String): Precheck {
        val t = Py.strip(Normalizer.normalize(transcript, Normalizer.Form.NFC))
        val bare = Py.strip(t, " .,!?…-—\"'«»()[]")
        if (content(words(bare)).isEmpty()) return Precheck(true, "", if (bare.isNotEmpty()) "filler_only" else "empty")
        if (HALLU_FULL.matcher(bare).find()) return Precheck(true, "", "asr_hallucination")
        val cut = Py.rstrip(HALLU_TAIL.matcher(t).replaceAll(""))
        if (cut != t && cut.isNotEmpty()) return Precheck(false, cut, "tail_removed")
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

    /** guard.repair. */
    fun repair(output: String, transcript: String, ctx: CtxV2?): String {
        var o = THINK.matcher(output).replaceAll("")
        o = Py.strip(CHAT_TOKENS.matcher(o).replaceAll(""))
        o = Py.strip(LABEL.matcher(o).replaceFirst(""))
        val t = Py.strip(transcript)
        if (o.startsWith("```") && o.endsWith("```") && Py.len(o) > 6 && !t.startsWith("```")) {
            o = Py.strip(FENCE.matcher(o).replaceAll(""))
        }
        while (Py.len(o) >= 2) {
            val q = o[0]
            val close = QUOTE_PAIRS[q] ?: break
            if (!o.endsWith(close) || t.startsWith(q) || o.count { it == q } != (if (q == close) 2 else 1)) break
            o = Py.strip(o.substring(1, o.length - 1))
        }
        val before = Py.strip(ctx?.field?.beforeCursor ?: "")
        if (Py.len(before) >= 15 && o.startsWith(before)) o = Py.lstrip(o.substring(before.length))
        return o
    }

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
        const val GUARD_VERSION = "guard.v2.0"

        val FILLERS: Set<String> = """э ээ эээ э-э э-э-э м мм ммм м-м хм гм а-а ну эм ам
um uh uhm uh-huh erm er hmm hm mm mmm ah eh""".split(' ', '\n').filter { it.isNotEmpty() }.toSet()

        private const val W = "[" + Py.W + "]"
        private const val S = "[" + Py.S + "]"
        private const val NS = "[^" + Py.S + "]"
        /** A Python `re.I` pattern: explicit case classes ([Py.ignoreCase]), `.` = anything but "\n". */
        private fun ci(pattern: String, flags: Int = 0): Pattern = Pattern.compile(Py.ignoreCase(pattern), flags or Pattern.UNIX_LINES)

        private val HALLU_FULL = ci(
            "^(?:\\[?$S*(?:blank_audio|silence|music|музыка|тишина|аплодисменты|смех)$S*\\]?|" +
                "\\(?$S*(?:music|музыка)$S*\\)?|" +
                "thanks? (?:you )?for watching!?|thank you for watching!?|please subscribe.*|" +
                "продолжение следует\\.*|спасибо за просмотр!?|подписывайтесь на канал.*|" +
                "субтитры (?:сделал|делал|создавал|подготовил)$W*$S.*|редактор субтитров$S.*|" +
                "корректор$S+$NS+\\.$S*$NS+|dimatorzok)$",
        )
        private val HALLU_TAIL = ci(
            "(?:(?<=[.!?…])$S*|$S+)(?:продолжение следует\\.*|субтитры (?:сделал|делал|создавал|подготовил)$W*$S.*|" +
                "редактор субтитров$S.*|thanks? for watching!?|thank you for watching!?|\\[blank_audio\\])$S*$",
        )
        private val THINK = Pattern.compile("<think>.*?</think>$S*|^.*?</think>$S*", Pattern.DOTALL)
        private val CHAT_TOKENS = Pattern.compile("<\\|[a-z_]+\\|>|<\\|im_end\\|>|<\\|endoftext\\|>")
        private val LABEL = ci(
            "^$S*(?:output|edited text|edited|result|corrected text|text|вывод|результат|текст|" +
                "исправленный текст|отредактированный текст)$S*:$S*",
        )
        private val FENCE = Pattern.compile("^```$W*\\n?|\\n?```$", Pattern.UNIX_LINES)
        private val QUOTE_PAIRS = mapOf('"' to '"', '«' to '»', '“' to '”', '\'' to '\'', '`' to '`')
    }
}
