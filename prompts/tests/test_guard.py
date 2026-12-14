"""Contract tests for prompts/guard.py. The Kotlin port must pass the same cases."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guard as g  # noqa: E402

TG = {"app": {"category": "messaging"}, "field": {"kind": "message"}}


def ctx(cat="messaging", **kw):
    c = {"app": {"category": cat}, "field": {"kind": "message"}}
    c.update(kw)
    return c


class Precheck(unittest.TestCase):
    def test_skip(self):
        for t in ["", "  ", "э", "Ммм...", "ну э-э ммм", "uh um", "Um.", "[BLANK_AUDIO]", "Thanks for watching!",
                  "Продолжение следует...", "Субтитры сделал DimaTorzok", "Субтитры создавал DimaTorzok",
                  "Редактор субтитров А.Синецкая Корректор А.Егорова", "(музыка)", "Спасибо за просмотр!"]:
            self.assertTrue(g.precheck(t).skip, t)

    def test_keep(self):
        for t in ["ну да", "ок", "Да, конечно.", "um yes", "thanks", "Продолжение следует завтра, обещаю"]:
            p = g.precheck(t)
            self.assertFalse(p.skip, t)
            self.assertEqual(p.transcript, t)

    def test_tail(self):
        p = g.precheck("Буду через десять минут. Субтитры сделал DimaTorzok")
        self.assertEqual((p.skip, p.transcript, p.reason), (False, "Буду через десять минут.", "tail_removed"))
        self.assertEqual(g.precheck("see you soon. Thanks for watching!").transcript, "see you soon.")


class Repair(unittest.TestCase):
    def test_think_and_tokens(self):
        self.assertEqual(g.repair("<think>\nhmm\n</think>\n\nПривет.", "привет"), "Привет.")
        self.assertEqual(g.repair("Привет.<|im_end|>", "привет"), "Привет.")
        self.assertEqual(g.repair("</think>Привет.", "привет"), "Привет.")

    def test_labels_quotes(self):
        self.assertEqual(g.repair("Output: Hello there.", "hello there"), "Hello there.")
        self.assertEqual(g.repair("Текст: Привет.", "привет"), "Привет.")
        self.assertEqual(g.repair('"Hello there."', "hello there"), "Hello there.")
        self.assertEqual(g.repair("«Привет»", "привет"), "Привет")
        self.assertEqual(g.repair("```\nls -la\n```", "эл эс минус эл эй"), "ls -la")
        # quotes that are part of the text stay
        self.assertEqual(g.repair('"A" and "B"', "a and b"), '"A" and "B"')
        self.assertEqual(g.repair('"quoted"', '"quoted"'), '"quoted"')

    def test_before_cursor_repeat(self):
        c = ctx("email", field={"kind": "email_body", "before_cursor": "Hi Priya, thanks for the draft."})
        self.assertEqual(g.repair("Hi Priya, thanks for the draft. I will review it.", "i will review it", c),
                         "I will review it.")


class Rules(unittest.TestCase):
    def v(self, tr, out, c=TG):
        return g.guard(tr, out, c)

    def test_accept(self):
        cases = [
            ("ну короче давай в три нет в четыре", "Давай в 4."),
            ("тимур галеев уже выдал доступ к клик хаусу", "Тимур Галиев уже выдал доступ к ClickHouse."),
            ("я поднял эластик и кибану локально через докер компоуз",
             "Я поднял Elasticsearch и Kibana локально через Docker Compose."),
            ("sarah dot connor at sky net dot io", "sarah.connor@skynet.io"),
            ("слушай давай сделаем code review завтра and i still need to test it",
             "Слушай, давай сделаем code review завтра, and I still need to test it."),
            ("things to do first call the bank second renew the passport",
             "Things to do:\n1. Call the bank.\n2. Renew the passport."),
            ("Sure, I'll be there at six.", "Sure, I'll be there at 6."),
        ]
        for tr, out in cases:
            self.assertEqual(self.v(tr, out).action, "accept", (tr, out, self.v(tr, out)))

    def test_screen_term_restoration_and_rewrites_accepted(self):
        cases = [
            ("джипити пять шесть луна", "GPT-5.6 Luna"),
            ("тимофей гаврилов уже обновил ингресс энджин икс и серт менеджер",
             "Тимофей Гаврилов уже обновил ingress-nginx и cert-manager."),
            ("логи смотри в графане через локи", "Логи смотри в Grafana через Loki."),
            ("я закоммитил в гитхаб и запустил сиай", "Я закоммитил в GitHub и запустил CI."),
            ("гит чекаут минус бэ фикс", "git checkout -b fix"),
            ("ну короче я хотел сказать что наверное не смогу прийти завтра", "Не смогу прийти завтра."),
            ("ок", "Окей, договорились, напишу чуть позже как освобожусь."),
            ("привет как дела", "Привет! Как дела?"),
        ]
        for tr, out in cases:
            v = self.v(tr, out)
            self.assertEqual((v.text, v.action, v.reason), (out, "accept", "ok"), (tr, out, v))

    def test_repaired_output_accepted(self):
        v1 = self.v("джипити пять шесть луна", "<think>\nreasoning\n</think>\n\nGPT-5.6 Luna")
        self.assertEqual((v1.text, v1.action, v1.reason), ("GPT-5.6 Luna", "accept", "repaired"))
        v2 = self.v("эл эс минус эл эй", "```\nls -la\n```")
        self.assertEqual((v2.text, v2.action, v2.reason), ("ls -la", "accept", "repaired"))
        v3 = self.v("привет", "Текст: «Привет.»<|im_end|>")
        self.assertEqual((v3.text, v3.action, v3.reason), ("Привет.", "accept", "repaired"))

    def test_r1_empty(self):
        v1 = self.v("привет как дела", "")
        self.assertEqual((v1.text, v1.action, v1.reason), ("Привет как дела", "fallback", "R1_empty"))
        v2 = self.v("привет как дела", "   ")
        self.assertEqual((v2.text, v2.action, v2.reason), ("Привет как дела", "fallback", "R1_empty"))
        v3 = self.v("привет как дела", "<think>only thinking</think>")
        self.assertEqual((v3.text, v3.action, v3.reason), ("Привет как дела", "fallback", "R1_empty"))

    def test_empty_on_noise(self):
        self.assertEqual(self.v("э", "Э.").action, "empty")
        self.assertEqual(self.v("Thanks for watching!", "Thanks for watching!").text, "")


class Fallback(unittest.TestCase):
    def test_caps(self):
        self.assertEqual(g.fallback_text("привет", TG), "Привет")
        self.assertEqual(g.fallback_text("best ramen", ctx("search")), "best ramen")
        mid = ctx(field={"kind": "message", "before_cursor": "Купил билеты на"})
        self.assertEqual(g.fallback_text("концерт в субботу", mid), "концерт в субботу")
        end = ctx(field={"kind": "message", "before_cursor": "Привет!"})
        self.assertEqual(g.fallback_text("как дела", end), "Как дела")


if __name__ == "__main__":
    unittest.main()
