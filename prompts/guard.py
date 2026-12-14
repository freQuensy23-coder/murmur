#!/usr/bin/env python3
"""Deterministic output guard for Murmur post-processing — executable reference (v2).

The Android (Kotlin) implementation is a port of this file and must pass prompts/tests/test_guard.py
(the cases there are the contract). No third-party dependencies.

Frozen as GUARD_VERSION (below). Any behaviour change bumps GUARD_VERSION (run metadata records it).

Two entry points:

  precheck(transcript) -> Pre(skip: bool, transcript: str, reason: str)
      Runs BEFORE the LLM. skip=True: insert nothing and do not call the LLM (silence/filler-only input or a
      known ASR hallucination). Otherwise returns the transcript with known hallucination tails removed.

  guard(transcript, output, ctx) -> Verdict(text, action, reason)
      Runs AFTER the LLM. action is "accept" (model text, possibly repaired), "fallback" (insert the
      transcript, see fallback_text) or "empty" (insert nothing). `reason` is a short machine code for counters.

Order of the post-LLM rules:
  repair  strip <think>…</think>, chat tokens, a leading label ("Output:", "Текст:" …), wrapping quotes/backticks
          that the transcript did not have, and a repeated copy of the field text before the cursor
  R1 empty  output empty after repair while the transcript has a non-filler word               -> fallback
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

FILLERS = frozenset("""э ээ эээ э-э э-э-э м мм ммм м-м хм гм а-а ну эм ам
um uh uhm uh-huh erm er hmm hm mm mmm ah eh""".split())

# Whole-transcript ASR hallucinations on silence (Whisper family) and markers. Matched case-insensitively
# against the transcript with punctuation stripped at the ends.
_HALLU_FULL = re.compile(
    r"^(?:\[?\s*(?:blank_audio|silence|music|музыка|тишина|аплодисменты|смех)\s*\]?|"
    r"\(?\s*(?:music|музыка)\s*\)?|"
    r"thanks? (?:you )?for watching!?|thank you for watching!?|please subscribe.*|"
    r"продолжение следует\.*|спасибо за просмотр!?|подписывайтесь на канал.*|"
    r"субтитры (?:сделал|делал|создавал|подготовил)\w*\s.*|редактор субтитров\s.*|"
    r"корректор\s+\S+\.\s*\S+|dimatorzok)$", re.I)
# The same phrases when they trail real speech ("Буду через 10 минут. Субтитры сделал DimaTorzok").
_HALLU_TAIL = re.compile(
    r"(?:(?<=[.!?…])\s*|\s+)(?:продолжение следует\.*|субтитры (?:сделал|делал|создавал|подготовил)\w*\s.*|"
    r"редактор субтитров\s.*|thanks? for watching!?|thank you for watching!?|\[blank_audio\])\s*$", re.I)

_THINK = re.compile(r"<think>.*?</think>\s*|^.*?</think>\s*", re.S)
_CHAT_TOKENS = re.compile(r"<\|[a-z_]+\|>|<\|im_end\|>|<\|endoftext\|>")
_LABEL = re.compile(r"^\s*(?:output|edited text|edited|result|corrected text|text|вывод|результат|текст|"
                    r"исправленный текст|отредактированный текст)\s*:\s*", re.I)
_WORD = re.compile(r"[\w]+(?:[-'’][\w]+)*")
_QUOTE_PAIRS = {'"': '"', "«": "»", "“": "”", "'": "'", "`": "`"}

GUARD_VERSION = "guard.v2.0"


@dataclass(frozen=True)
class Pre:
    skip: bool
    transcript: str
    reason: str


@dataclass(frozen=True)
class Verdict:
    text: str
    action: str  # accept | fallback | empty
    reason: str


# ---------------------------------------------------------------- helpers
def _words(s: str) -> list[str]:
    return [w.casefold().replace("ё", "е") for w in _WORD.findall(s or "")]


def _content(ws: list[str]) -> list[str]:
    return [w for w in ws if w not in FILLERS]


# ---------------------------------------------------------------- pre-LLM
def precheck(transcript: str) -> Pre:
    t = unicodedata.normalize("NFC", transcript or "").strip()
    bare = t.strip(" .,!?…-—\"'«»()[]")
    if not _content(_words(bare)):
        return Pre(True, "", "filler_only" if bare else "empty")
    if _HALLU_FULL.match(bare):
        return Pre(True, "", "asr_hallucination")
    cut = _HALLU_TAIL.sub("", t).rstrip()
    if cut != t and cut:
        return Pre(False, cut, "tail_removed")
    return Pre(False, t, "ok")


# ---------------------------------------------------------------- post-LLM
def fallback_text(transcript: str, ctx: dict | None = None) -> str:
    """Raw transcript, first letter capitalised unless the field is search/address/code or the cursor is
    mid-sentence."""
    t = (transcript or "").strip()
    ctx = ctx or {}
    cat = (ctx.get("app") or {}).get("category")
    before = ((ctx.get("field") or {}).get("before_cursor") or "").rstrip()
    mid = bool(before) and not re.search(r"[.!?…:\n]$", before)
    if t and cat not in ("search", "address", "code") and not mid:
        t = t[0].upper() + t[1:]
    return t


def repair(output: str, transcript: str, ctx: dict | None = None) -> str:
    o = _THINK.sub("", output or "")
    o = _CHAT_TOKENS.sub("", o).strip()
    o = _LABEL.sub("", o, count=1).strip()
    t = (transcript or "").strip()
    if o.startswith("```") and o.endswith("```") and len(o) > 6 and not t.startswith("```"):
        o = re.sub(r"^```\w*\n?|\n?```$", "", o).strip()
    while len(o) >= 2 and o[0] in _QUOTE_PAIRS and o.endswith(_QUOTE_PAIRS[o[0]]) and not t.startswith(o[0]) \
            and o.count(o[0]) == (2 if o[0] == _QUOTE_PAIRS[o[0]] else 1):
        o = o[1:-1].strip()
    before = (((ctx or {}).get("field") or {}).get("before_cursor") or "").strip()
    if len(before) >= 15 and o.startswith(before):
        o = o[len(before):].lstrip()
    return o


def guard(transcript: str, output: str, ctx: dict | None = None) -> Verdict:
    ctx = ctx or {}
    pre = precheck(transcript)
    if pre.skip:
        return Verdict("", "empty", pre.reason)
    tr = pre.transcript
    o = repair(output, tr, ctx)
    if not o:
        return Verdict(fallback_text(tr, ctx), "fallback", "R1_empty")
    return Verdict(o, "accept", "ok" if o == (output or "").strip() else "repaired")


if __name__ == "__main__":
    import json
    import sys
    a = json.loads(sys.stdin.read())
    print(json.dumps(guard(a["transcript"], a["output"], a.get("ctx")).__dict__, ensure_ascii=False))
