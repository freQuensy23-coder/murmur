#!/usr/bin/env python3
"""Deterministic pre/post steps around the Murmur cleanup LLM — executable reference (v3).

The Android (Kotlin) implementation is a port of this file and must pass prompts/tests/test_guard.py
(the cases there are the contract). No third-party dependencies.

Frozen as GUARD_VERSION (below). Any behaviour change bumps GUARD_VERSION (run metadata records it).

Nothing here judges or rejects what the model wrote: there are no length, loop, script, preamble, distractor or
leaked-text rules (removed in guard.v2.0 and guard.v3.0). What is left only handles facts:

  precheck(transcript) -> Pre(skip: bool, transcript: str, reason: str)
      Runs BEFORE the LLM. skip=True: insert nothing and do not call the LLM, because the transcript has no word
      at all (silence) or only hesitation sounds (FILLERS: "э", "мм", "um", ...). Otherwise returns the
      transcript as recognised (NFC, outer whitespace trimmed).

  guard(transcript, output, ctx) -> Verdict(text, action, reason)
      Runs AFTER the LLM. action is "accept" (the model text), "fallback" (insert the transcript, see
      fallback_text) or "empty" (precheck skip: insert nothing). `reason` is a short machine code for counters.

  repair  strip chat-template control strings (<|im_end|> ...), a complete <think>...</think> block (thinking is
          off in every template) and surrounding whitespace; never touches the words of the answer
  R1_empty  output empty after repair (the model returned nothing)                                 -> fallback
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

FILLERS = frozenset("""э ээ эээ э-э э-э-э м мм ммм м-м хм гм а-а ну эм ам
um uh uhm uh-huh erm er hmm hm mm mmm ah eh""".split())

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_CHAT_TOKENS = re.compile(r"<\|[a-z_]+\|>|<\|im_end\|>|<\|endoftext\|>")
_WORD = re.compile(r"[\w]+(?:[-'’][\w]+)*")

GUARD_VERSION = "guard.v3.0"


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


def repair(output: str, transcript: str = "", ctx: dict | None = None) -> str:
    """Model-protocol cleanup only; transcript and ctx are unused (kept for the call signature)."""
    o = _THINK.sub("", output or "")
    return _CHAT_TOKENS.sub("", o).strip()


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
