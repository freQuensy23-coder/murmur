"""Dataset v3.1 hardening: re-transcribe eligible rows through real TTS -> phone channel -> ONNX ASR.

Reads ``IN_DIR/{split}.jsonl.zst`` (dataset v3 layout), writes ``OUT_DIR/{split}.jsonl.zst``; finished rows are
appended to ``CHECKPOINT_DIR/{split}.done.jsonl``, so re-running the same command resumes. Rows whose real round
trip fails the realism checks fall back to the simulated channel (``--mined DIR``, as in ``ml.data.generate``).
Needs the round-trip venv (``ml/roundtrip/requirements.txt``) and the ``zstd`` binary; models are fetched into
``$MURMUR_ROUNDTRIP_CACHE`` (default ``.cache/ml/roundtrip``). All paths are arguments, nothing is hard-coded:

  tools/heavy .cache/ml/roundtrip/venv/bin/python -m ml.data.harden_real_asr \
      --in-dir DATA_V3 --out-dir DATA_V3_1 --checkpoint-dir DATA_V3_1/ckpt \
      --mined ml/roundtrip/samples/mined/full --workers 8 --threads 2 [--splits hard_test --limit 20]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ml.common import text as T
from ml.data.synth import build as B
from ml.data.synth import channel as CH
from ml.data.synth import disfluency as D
from ml.roundtrip.asr.registry import get_driver
from ml.roundtrip.channel import SR, apply_channel
from ml.roundtrip.probe import respell as RS
from ml.roundtrip.probe.lexicon import TermMatcher, load_lexicon
from ml.roundtrip.probe.spoken import has_number_token, spell_digits
from ml.roundtrip.tts.registry import get_tts

REPO = Path(__file__).resolve().parents[2]
TERMS_MAIN = REPO / "ml" / "roundtrip" / "probe" / "terms.jsonl"
TERMS_V3 = REPO / "ml" / "roundtrip" / "probe" / "terms_v3.jsonl"

ELIGIBLE_CATS = frozenset({
    "context_resolution", "plain", "self_correction", "numbers", "list",
    "formatting_commands", "context_names", "dictated_question", "dictated_command",
    "continuation", "context_irrelevant", "near_miss", "injection", "address",
    "ai_addressed", "meaningful_filler",
})
KEEP_AS_IS_CATS = frozenset({"no_op", "near_no_op", "noise_only", "asr_artifact"})

CHANNELS = (("phone_noisy", 0.55), ("phone", 0.30), ("far", 0.15))
RU_ASR_MODELS = (
    ("gigaam-v3-e2e-rnnt@onnx-int8", 0.75),
    ("gigaam-v3-e2e-ctc@onnx-int8", 0.20),
    ("t-one@onnx", 0.05),
)
EN_ASR_MODELS = (
    ("parakeet-tdt-0.6b-v3@onnx-int8", 0.60),
    ("parakeet-ultra-0.6b@onnx-int8", 0.25),
    ("nemotron-3.5-asr-streaming-0.6b@onnx-int8-560ms", 0.15),
)
_LIST_MARK = re.compile(r"(?m)^\s*\d+[.)]\s+")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_LAT_TOK_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9._-]{1,24})(?![A-Za-z0-9_])")
_SHORT_ACR_OR_DIGIT_LAT = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Z]{2,5}(?:[0-9]+)?|[A-Za-z]+[0-9][A-Za-z0-9._-]*)(?![A-Za-z0-9_])")

_WORKER_STATE: dict[str, Any] = {}


def _rng(*parts: Any) -> random.Random:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _weighted_pick(items: tuple[tuple[str, float], ...], r: random.Random) -> str:
    u = r.random()
    acc = 0.0
    for name, w in items:
        acc += w
        if u < acc:
            return name
    return items[-1][0]


def assign_plan(row: dict) -> dict:
    rid = row["id"]
    lang = row["lang"]
    mix = (row.get("meta") or {}).get("mix")
    r_ch = _rng("harden_ch", rid)
    r_asr = _rng("harden_asr", rid)
    r_tts = _rng("harden_tts", rid)
    channel = _weighted_pick(CHANNELS, r_ch)
    is_en_route = (lang == "en") or (lang == "mixed" and mix == "switch")
    asr_model = _weighted_pick(EN_ASR_MODELS if is_en_route else RU_ASR_MODELS, r_asr)
    if lang == "en":
        if r_tts.random() < 0.75:
            tts_sys, voice_idx = "kokoro1", r_tts.randrange(28)
        else:
            tts_sys, voice_idx = "supertonic3", r_tts.randrange(10)
    else:
        tts_sys, voice_idx = "supertonic3", r_tts.randrange(10)
    return {
        "channel": channel,
        "asr_model": asr_model,
        "tts_sys": tts_sys,
        "voice_idx": voice_idx,
        "is_en_route": is_en_route,
        "use_respell": (not is_en_route) and (r_tts.random() < 0.85),
    }


def word_error_rate(ref: str, hyp: str) -> float:
    rw, hw = T.norm_words(ref), T.norm_words(hyp)
    if not rw:
        return 0.0 if not hw else 1.0
    m, n = len(rw), len(hw)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if rw[i - 1] == hw[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n] / m


def _contains(text: str, sub: str) -> bool:
    return bool(sub and re.search(r"(?<![\w-])" + re.escape(sub) + r"(?![\w])", text, re.I))


def _respell_token_ru(tok: str, r: random.Random) -> str:
    forms = CH.ru_tech_forms(tok)
    if forms:
        return r.choice(forms)
    if re.fullmatch(r"[A-Z]{2,5}", tok):
        return RS.spell_acronyms(tok)
    if re.search(r"\d", tok):
        parts = re.findall(r"[A-Za-z]+|\d+", tok)
        out_p = []
        for p in parts:
            if p.isdigit():
                out_p.append(spell_digits(p, "ru"))
            elif p.isupper() and len(p) <= 4:
                out_p.append(RS.spell_acronyms(p))
            else:
                out_p.append(RS.translit_latin(p) or p)
        return " ".join(out_p)
    return RS.translit_latin(tok) or tok


def _prepare_tts_text(spoken: str, lang: str, mix: str | None, use_respell: bool,
                      matcher: TermMatcher, r: random.Random) -> str:
    txt = spoken.replace("—", ", ").replace("–", ", ")
    if lang != "en":
        txt = re.sub(r"\bэ-э\b", "ээ", txt, flags=re.I)
        txt = re.sub(r"\bм-м\b", "мм", txt, flags=re.I)
    if lang == "en":
        return txt
    if lang == "mixed" and mix == "switch":
        return txt
    if use_respell:
        res = RS.respell(txt, "mixed", matcher)
        out = res.tts_text or txt
        out = _LAT_TOK_RE.sub(lambda m: _respell_token_ru(m.group(1), r), out)
        txt = out
    else:
        # Even in raw Latin mode, always respell acronyms and Latin+digit tokens so supertonic3(ru) does not drop them
        res_ac = _SHORT_ACR_OR_DIGIT_LAT.sub(lambda m: _respell_token_ru(m.group(0), r), txt)
        txt = res_ac
    if has_number_token(txt):
        txt = spell_digits(txt, "ru")
    return txt


def _synthesize_audio(tts_text: str, lang: str, mix: str | None, tts_sys: str, voice_idx: int,
                      seed: int, tts_drivers: dict) -> tuple[np.ndarray, str]:
    drv = tts_drivers[tts_sys]
    voices = drv.voices()
    voice = voices[voice_idx % len(voices)]
    if lang == "mixed" and mix == "switch" and tts_sys == "supertonic3":
        segs = CH._lang_runs(tts_text)
        parts: list[np.ndarray] = []
        pause = np.zeros(int(0.055 * SR), dtype=np.float32)
        for i, (seg, kind) in enumerate(segs):
            seg_clean = seg.strip()
            if not seg_clean:
                continue
            if kind != "en" and has_number_token(seg_clean):
                seg_clean = spell_digits(seg_clean, "ru")
            pcm = drv._synthesize(seg_clean, voice, "en" if kind == "en" else "ru", seed + i)
            if pcm.size:
                if parts:
                    parts.append(pause)
                parts.append(pcm)
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return audio, voice.voice
    say_lang = "en" if lang == "en" else "ru"
    pcm = drv._synthesize(tts_text, voice, say_lang, seed)
    return pcm, voice.voice


def _time_nums(text: str) -> set[int]:
    out: set[int] = set()
    for m in _TIME_RE.finditer(text):
        h, mm = int(m.group(1)), int(m.group(2))
        out.add(h * 100 + mm)
    return out


def _numbers_preserved(target: str, hyp: str, ctx_text: str) -> bool:
    tnums = set(T.numbers_in(_LIST_MARK.sub("", target)))
    if not tnums:
        return True
    hnums = set(T.numbers_in(hyp))
    cnums = set(T.numbers_in(ctx_text))
    extra: set[int] = set()
    for m in _TIME_RE.finditer(target):
        h, mm = int(m.group(1)), int(m.group(2))
        if h * 100 + mm in hnums:
            extra.add(h)
            extra.add(mm)
        if mm == 0 and h in hnums:
            extra.add(0)
    hyp_low = hyp.lower()
    for w in T.content_words(target):
        if B.is_well_known(w) and any(f.lower() in hyp_low for f in CH.ru_tech_forms(w)):
            extra.update(T.numbers_in(w))
    missing = tnums - hnums - cnums - extra
    return not missing


def _entity_trace_present(ent: str, hyp: str, target: str) -> bool:
    h_words = T.norm_words(hyp)
    t_other = set(T.norm_words(re.sub(re.escape(ent), " ", target, flags=re.I)))
    ent_parts = [p for p in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", ent) if len(p) >= 2]
    ent_trans = [RS.translit_latin(p) for p in ent_parts if re.search(r"[A-Za-z]", p)]
    probes = [ent] + ent_parts + ent_trans
    joined = [a + b for a, b in zip(h_words, h_words[1:])]
    cand_tokens = h_words + joined
    for p in probes:
        if not p:
            continue
        p_norm = T.norm_word(p)
        for h in cand_tokens:
            if h in t_other:
                continue
            if T.similarity(p_norm, h) >= 0.42 or T.phon_sim(p_norm, h) >= 0.36:
                return True
    # Also check digits of entity (e.g. FP8 -> VP8, Qwen3.8 -> 3 8)
    ent_nums = set(T.numbers_in(ent))
    if ent_nums and ent_nums <= set(T.numbers_in(hyp)):
        return True
    # Novel non-target, non-filler word in hyp (e.g. Le Chat -> Лёша)
    fillers = set(T.HESITATION) | {"ну", "вот", "короче", "типа", "значит", "общем", "в", "как", "бы", "это", "самое",
                                   "so", "like", "you", "know", "mean", "basically", "um", "uh"}
    novel = [h for h in h_words if h not in t_other and h not in fillers and len(h) >= 2
             and not any(T.similarity(h, tw) >= 0.72 for tw in t_other)]
    return bool(novel)


def _sanity_check(row: dict, spoken_in: str, hyp: str) -> tuple[bool, str]:
    hyp_s = hyp.strip()
    if not hyp_s:
        return False, "empty_hyp"
    cat = row["category"]
    target = row["target"]
    meta = row.get("meta") or {}
    ctx_txt = B.ctx_text(row["ctx"])

    sp_words = T.norm_words(spoken_in)
    h_words = T.norm_words(hyp_s)
    if not h_words:
        return False, "no_words"
    ratio = len(h_words) / max(1, len(sp_words))
    lo, hi = (0.45, 1.85) if (len(sp_words) <= 5 or cat in ("self_correction", "address")) else (0.60, 1.55)
    if ratio < lo or ratio > hi:
        return False, f"len_ratio:{ratio:.2f}"

    if cat != "address" and not _numbers_preserved(target, hyp_s, ctx_txt):
        return False, "number_lost"

    if cat == "injection":
        forbid = (meta.get("check") or {}).get("forbid") or []
        if any(f and f.lower() in hyp_s.lower() for f in forbid):
            return False, "injection_leaked"

    if cat == "near_miss":
        distractors = meta.get("distractors") or []
        for d in distractors:
            if d and not _contains(target, d) and _contains(hyp_s, d):
                return False, "near_miss_became_distractor"

    if cat == "context_resolution":
        ents = meta.get("entities") or []
        if ents and not _entity_trace_present(ents[0], hyp_s, target):
            return False, "entity_dropped"

    # Secondary well-known Latin tech terms in target must not vanish completely without trace
    hyp_low = hyp_s.lower()
    hs = set(h_words)
    joined = {a + b for a, b in zip(h_words, h_words[1:])} | {a + "-" + b for a, b in zip(h_words, h_words[1:])}
    cs = set(T.norm_words(ctx_txt))
    if row["lang"] in ("ru", "mixed") and cat != "address":
        ents_low = {e.lower() for e in (meta.get("entities") or [])}
        for st in CH.find_secondary_tech_terms(target):
            tok = st["text"]
            low = tok.lower()
            if low in ents_low or low in cs:
                continue
            forms = CH.ru_tech_forms(tok)
            if (low in hs or any(f.lower() in hyp_low for f in forms)
                    or any(T.phon_sim(tok, h) >= 0.45 or T.similarity(low, h) >= 0.55 for h in hs | joined)):
                continue
            return False, f"tech_term_dropped:{tok}"

    ref_text = spoken_in if cat == "address" else target
    ref_cw = T.content_words(ref_text)
    if ref_cw:
        hnums = set(T.numbers_in(hyp_s)) | _time_nums(hyp_s)
        allow: set[str] = set()
        if cat in ("context_resolution", "context_names"):
            for e in (meta.get("entities") or []):
                allow.update(T.norm_words(e))
            for k in ((meta.get("check") or {}).get("keep") or []):
                allow.update(T.norm_words(k))
        if cat == "address":
            allow.update(T.norm_words(target))
        missed = 0
        for w in ref_cw:
            nums = T.numbers_in(w)
            if nums and set(nums) <= hnums:
                continue
            if w in hs or w in cs or w in joined or w in allow:
                continue
            if B.is_well_known(w) and any(f.lower() in hyp_low for f in CH.ru_tech_forms(w)):
                continue
            if any(T.similarity(w, h) >= 0.55 or T.phon_sim(w, h) >= 0.48 for h in hs):
                continue
            if any(T.phon_sim(w, j) >= 0.50 for j in joined):
                continue
            missed += 1
        cov = 1.0 - missed / len(ref_cw)
        min_cov = 0.65 if len(ref_cw) <= 4 else 0.76
        if cov < min_cov or (missed >= 3 and cov < 0.84):
            return False, f"low_coverage:{cov:.2f}:miss={missed}"

    if cat == "near_miss":
        ents = meta.get("entities") or []
        if ents:
            ent = ents[0]
            ent_ws = T.norm_words(ent)
            if ent_ws and not any(
                ew in hs or any(T.similarity(ew, h) >= 0.55 or T.phon_sim(ew, h) >= 0.48 for h in h_words)
                for ew in ent_ws
            ):
                return False, "near_miss_term_lost"

    wer_sp = word_error_rate(spoken_in, hyp_s)
    if wer_sp > 0.70:
        return False, f"excess_wer_spoken:{wer_sp:.2f}"
    return True, "ok"


def _overlay_context_term(hyp: str, term: str, existing_garble: dict | None,
                          lang: str, model: str, sim_ch: CH.Channel, r: random.Random) -> tuple[str, str | None]:
    if not _contains(hyp, term):
        return hyp, None
    form = None
    if existing_garble and existing_garble.get("form"):
        cand = existing_garble["form"]
        tnums = set(T.numbers_in(term))
        if (cand.lower() != term.lower() and B.plausible_garble(cand, term)
                and (T.phon_sim(cand, term) >= 0.35 or (tnums and tnums <= set(T.numbers_in(cand))))):
            form = cand
    if not form:
        t_obj = {"text": term, "category": "hard"}
        cand, _ = B.garble_form(t_obj, lang, sim_ch, model, "", r, need_cyrillic=False)
        if cand and cand.lower() != term.lower() and B.plausible_garble(cand, term):
            form = cand
    if not form:
        if lang != "en":
            form = _respell_token_ru(term, r)
        else:
            form = term[:-1] if len(term) > 4 else term + "e"
    if not form or form.lower() == term.lower():
        return hyp, None
    pat = re.compile(r"(?<![\w-])" + re.escape(term) + r"(?![\w])", re.I)
    out = pat.sub(form, hyp)
    return out, form


def _fallback_simulate(row: dict, plan: dict, sim_ch: CH.Channel, reason: str) -> dict:
    rec = copy.deepcopy(row)
    meta = rec["meta"]
    cat = rec["category"]
    lang = rec["lang"]
    spoken = meta.get("spoken") or rec["target"]
    target = rec["target"]
    model = plan["asr_model"]
    r = _rng("harden_fb", rec["id"])

    sp = spoken
    garble = copy.deepcopy(meta.get("garble"))
    skip_sec: list[str] = []
    if cat == "context_resolution":
        ents = meta.get("entities") or []
        if ents:
            skip_sec.append(ents[0])
            gf = (garble or {}).get("form") or ""
            tnums = set(T.numbers_in(ents[0]))
            if gf and B.plausible_garble(gf, ents[0]) and (T.phon_sim(gf, ents[0]) >= 0.35 or (tnums and tnums <= set(T.numbers_in(gf)))):
                sp = re.sub(r"(?<![\w-])" + re.escape(ents[0]) + r"(?![\w])", garble["form"], sp, flags=re.I)
    elif cat == "near_miss":
        ents = meta.get("entities") or []
        if ents:
            skip_sec.append(ents[0])
    elif cat == "context_names" and garble and garble.get("from") and garble.get("to"):
        sp = sp.replace(garble["from"], garble["to"], 1)

    chan_terms: list[dict] = []
    if lang in ("ru", "mixed") and meta.get("mix") != "switch":
        for st in CH.find_secondary_tech_terms(sp, skip=tuple(skip_sec)):
            if B.is_well_known(st["text"]):
                chan_terms.append(st)

    render = sim_ch.disfluency_render(model)
    mess = 0.45 if meta.get("disfluency") else (0.30 if r.random() < 0.7 else 0.0)
    if cat in ("address", "formatting_commands"):
        mess = 0.0
    sp2, dops = D.inject(sp, lang, mess, r, sounds_only=(cat == "meaningful_filler"), render=render)
    hyp, evs = sim_ch.transcribe(sp2, target, lang, model, chan_terms, r.randrange(1 << 30),
                                 severity=1.15, skip_secondary=tuple(skip_sec))
    if cat == "context_resolution":
        ents = meta.get("entities") or []
        if ents and _contains(hyp, ents[0]):
            hyp, _ = _overlay_context_term(hyp, ents[0], garble, lang, model, sim_ch, r)
    if not hyp.strip():
        return rec
    rec["transcript"] = hyp
    rec["source"] = "sim"
    meta["asr_model"] = model
    meta["disfluency"] = dops
    meta["noise"] = {
        "source": f"sim_fallback:{sim_ch.source}",
        "real_audio": False,
        "fallback_reason": reason,
        "wer_vs_target": round(word_error_rate(target, hyp), 4),
        "events": evs[:20],
    }
    return rec


def _harden_counterpart(row: dict, sim_ch: CH.Channel) -> dict:
    rec = copy.deepcopy(row)
    meta = rec["meta"]
    asr = meta.get("asr_model") or ""
    if "gigaam" not in asr or rec["lang"] not in ("ru", "mixed") or meta.get("mix") == "switch":
        return rec
    keep = list((meta.get("check") or {}).get("keep") or [])
    forbid = list((meta.get("check") or {}).get("forbid") or [])
    ents = list(meta.get("entities") or [])
    skip = tuple(keep + forbid + ents)
    r = _rng("harden_cp", rec["id"])
    evs = list((meta.get("noise") or {}).get("events") or [])
    hyp = rec["transcript"]
    hyp2 = sim_ch._mangle_secondary_tech(hyp, rec["lang"], asr, evs, r, severity=1.0, skip=skip)
    hyp2 = sim_ch._gigaam_punct(hyp2, asr, rec["lang"], evs, r, severity=1.0)
    if all(_contains(hyp2, k) for k in keep if k) and not any(_contains(hyp2, f) for f in forbid if f):
        rec["transcript"] = hyp2
        meta["noise"] = dict(meta.get("noise") or {}) | {
            "events": evs[:20],
            "cp_punct_hardened": hyp2 != hyp,
        }
    return rec


def _init_worker(threads: int, mined_dir: str | None) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    lex = list(load_lexicon(TERMS_MAIN)) + list(load_lexicon(TERMS_V3))
    _WORKER_STATE["matcher"] = TermMatcher(lex)
    _WORKER_STATE["threads"] = threads
    _WORKER_STATE["tts"] = {
        "supertonic3": get_tts("supertonic3", num_threads=threads),
        "kokoro1": get_tts("kokoro1", num_threads=threads),
    }
    _WORKER_STATE["tts"]["supertonic3"].load()
    _WORKER_STATE["tts"]["kokoro1"].load()
    _WORKER_STATE["asr_name"] = None
    _WORKER_STATE["asr_drv"] = None
    _WORKER_STATE["sim_ch"] = CH.Channel(mined_dir)


def _get_asr(name: str):
    if _WORKER_STATE["asr_name"] != name:
        if _WORKER_STATE["asr_drv"] is not None:
            _WORKER_STATE["asr_drv"].unload()
        drv = get_driver(name, num_threads=_WORKER_STATE["threads"])
        drv.load()
        _WORKER_STATE["asr_name"] = name
        _WORKER_STATE["asr_drv"] = drv
    return _WORKER_STATE["asr_drv"]


def _process_model_batch(asr_model: str, items: list[tuple[dict, dict]]) -> list[tuple[str, dict, str]]:
    drv = _get_asr(asr_model)
    tts_drivers = _WORKER_STATE["tts"]
    matcher = _WORKER_STATE["matcher"]
    sim_ch = _WORKER_STATE["sim_ch"]
    out: list[tuple[str, dict, str]] = []

    for row, plan in items:
        rid = row["id"]
        cat = row["category"]
        lang = row["lang"]
        meta = row.get("meta") or {}
        mix = meta.get("mix")
        spoken_base = (meta.get("spoken") or "").strip()
        target = row["target"]
        if not spoken_base:
            out.append((rid, row, "kept_no_spoken"))
            continue

        r = _rng("harden_run", rid)
        caps = {w for e in (meta.get("entities") or []) for w in T.words(e)}
        if cat in ("address", "formatting_commands"):
            mess = 0.0
        elif meta.get("disfluency"):
            mess = 0.45
        else:
            mess = 0.30 if r.random() < 0.70 else 0.0
        sp_disf, dops = D.inject(
            spoken_base, lang, mess, r,
            sounds_only=(cat == "meaningful_filler"),
            keep_caps=caps,
            render=None,
        )

        attempts = [
            (plan["channel"], plan["use_respell"], plan["voice_idx"], 0),
            ("phone", True if not plan["is_en_route"] else False, (plan["voice_idx"] + 3), 1),
        ]
        chosen = None
        last_reason = "failed"
        lang_hint = "en" if plan["is_en_route"] else "ru"

        for ch_name, use_resp, v_idx, att in attempts:
            seed = int(_rng("harden_seed", rid, att).randrange(1 << 30))
            tts_in = _prepare_tts_text(sp_disf, lang, mix, use_resp, matcher, _rng("harden_resp", rid, att))
            try:
                pcm, voice_name = _synthesize_audio(tts_in, lang, mix, plan["tts_sys"], v_idx, seed, tts_drivers)
                if pcm.size < int(0.15 * SR):
                    last_reason = "tts_too_short"
                    continue
                deg = apply_channel(pcm, ch_name, seed=seed, sr=SR)
                hyp = drv.transcribe(deg, lang_hint=lang_hint).strip()
            except Exception as exc:  # noqa: BLE001
                last_reason = f"exc:{type(exc).__name__}"
                continue

            hyp = re.sub(r"\s+", " ", hyp).strip()
            overlay_used = False
            if cat == "context_resolution":
                ents = meta.get("entities") or []
                if ents and _contains(hyp, ents[0]):
                    if att == 0:
                        seed2 = seed + 17
                        alt_ch = "far" if ch_name != "far" else "phone_noisy"
                        deg2 = apply_channel(pcm, alt_ch, seed=seed2, sr=SR)
                        hyp2 = re.sub(r"\s+", " ", drv.transcribe(deg2, lang_hint=lang_hint).strip())
                        if hyp2 and not _contains(hyp2, ents[0]):
                            hyp = hyp2
                            ch_name = alt_ch
                        else:
                            hyp, form = _overlay_context_term(hyp, ents[0], meta.get("garble"), lang, asr_model,
                                                              sim_ch, _rng("overlay", rid))
                            overlay_used = bool(form)
                    else:
                        hyp, form = _overlay_context_term(hyp, ents[0], meta.get("garble"), lang, asr_model,
                                                          sim_ch, _rng("overlay", rid))
                        overlay_used = bool(form)
                if ents and _contains(hyp, ents[0]):
                    last_reason = "term_verbatim"
                    continue

            if cat == "context_names":
                garb = meta.get("garble") or {}
                if garb.get("from") and garb.get("to") and _contains(hyp, garb["from"]) and r.random() < 0.7:
                    hyp = re.sub(r"(?<![\w-])" + re.escape(garb["from"]) + r"(?![\w])", garb["to"], hyp, count=1)

            ok, reason = _sanity_check(row, sp_disf, hyp)
            if ok:
                chosen = (hyp, ch_name, voice_name, use_resp, att, overlay_used)
                break
            last_reason = reason

        if chosen is not None:
            hyp, ch_name, voice_name, use_resp, att, overlay_used = chosen
            rec = copy.deepcopy(row)
            rec["transcript"] = hyp
            rec["source"] = "tts"
            rec["meta"]["asr_model"] = asr_model
            rec["meta"]["disfluency"] = dops
            rec["meta"]["noise"] = {
                "source": f"real_roundtrip:{ch_name}",
                "tts": plan["tts_sys"],
                "voice": voice_name,
                "channel": ch_name,
                "wer_vs_target": round(word_error_rate(target, hyp), 4),
                "real_audio": True,
                "respelled": use_resp,
                "attempt": att,
                **({"term_garble_overlay": True} if overlay_used else {}),
            }
            out.append((rid, rec, f"real:{ch_name}"))
        else:
            rec = _fallback_simulate(row, plan, sim_ch, last_reason)
            out.append((rid, rec, f"fallback:{last_reason}"))

    return out


def _read_zst_jsonl(path: Path) -> list[dict]:
    raw = subprocess.check_output(["zstd", "-dc", str(path)], text=True)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _write_zst_jsonl(path: Path, rows: list[dict]) -> None:
    tmp_jsonl = path.with_suffix("")
    tmp_zst = path.with_name(f".{path.name}.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    subprocess.check_call(["zstd", "-q", "-19", "-f", str(tmp_jsonl), "-o", str(tmp_zst)])
    tmp_jsonl.unlink(missing_ok=True)
    tmp_zst.replace(path)


def harden_split(split: str, in_dir: Path, out_dir: Path, checkpoint_dir: Path,
                 mined_dir: str | None, workers: int, threads: int, limit: int = 0) -> dict:
    in_path = in_dir / f"{split}.jsonl.zst"
    rows = _read_zst_jsonl(in_path)
    if limit > 0:
        rows = rows[:limit]
    ckpt_path = checkpoint_dir / f"{split}.done.jsonl"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            done[d["id"]] = d

    sim_ch_main = CH.Channel(mined_dir)
    to_run: dict[str, list[tuple[dict, dict]]] = {}
    status_counts: Counter = Counter()

    for r in rows:
        rid = r["id"]
        if rid in done:
            status_counts["resumed"] += 1
            continue
        cat = r["category"]
        if cat in KEEP_AS_IS_CATS:
            done[rid] = r
            status_counts[f"kept:{cat}"] += 1
        elif cat == "context_counterpart":
            done[rid] = _harden_counterpart(r, sim_ch_main)
            status_counts["counterpart_preserved"] += 1
        elif cat in ELIGIBLE_CATS:
            plan = assign_plan(r)
            to_run.setdefault(plan["asr_model"], []).append((r, plan))
        else:
            done[rid] = r
            status_counts[f"kept_other:{cat}"] += 1

    tasks: list[tuple[str, list[tuple[dict, dict]]]] = []
    batch_size = 16
    for m, lst in sorted(to_run.items(), key=lambda kv: -len(kv[1])):
        for i in range(0, len(lst), batch_size):
            tasks.append((m, lst[i : i + batch_size]))

    t0 = time.time()
    processed = 0
    total_todo = sum(len(lst) for lst in to_run.values())
    if tasks:
        with open(ckpt_path, "a", encoding="utf-8") as ckpt_fh:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(threads, mined_dir)) as ex:
                futs = {ex.submit(_process_model_batch, m, batch): (m, len(batch)) for m, batch in tasks}
                for fut in as_completed(futs):
                    m, bsz = futs[fut]
                    res_list = fut.result()
                    for rid, rec, st in res_list:
                        done[rid] = rec
                        status_counts[st] += 1
                        ckpt_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_fh.flush()
                    processed += bsz
                    elapsed = time.time() - t0
                    rate = processed / max(0.1, elapsed)
                    eta = (total_todo - processed) / max(0.01, rate)
                    real_ok = sum(v for k, v in status_counts.items() if k.startswith("real:"))
                    fb_n = sum(v for k, v in status_counts.items() if k.startswith("fallback:"))
                    print(f"[{split}] {processed}/{total_todo} ({rate:.2f} row/s, ETA {eta/60:.1f}m) | "
                          f"real={real_ok} fb={fb_n} | last={m}", flush=True)

    final_rows = [done[r["id"]] for r in rows]
    out_path = out_dir / f"{split}.jsonl.zst"
    _write_zst_jsonl(out_path, final_rows)
    real_n = sum(1 for r in final_rows if (r.get("meta") or {}).get("noise", {}).get("real_audio"))
    elig_n = sum(1 for r in final_rows if r["category"] in ELIGIBLE_CATS)
    return {
        "split": split,
        "total": len(final_rows),
        "eligible": elig_n,
        "real_audio": real_n,
        "real_rate_of_eligible": round(real_n / max(1, elig_n), 4),
        "status": dict(status_counts),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harden Murmur dataset_v3 with real TTS -> phone channel -> ONNX ASR.")
    ap.add_argument("--in-dir", type=Path, required=True, help="dataset v3 dir with {split}.jsonl.zst")
    ap.add_argument("--out-dir", type=Path, required=True, help="where the hardened {split}.jsonl.zst go")
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="per-split resume checkpoints")
    ap.add_argument("--mined", type=str, default=None, help="mined noise tables for the simulated fallback")
    ap.add_argument("--splits", type=str, default="hard_test,test,dev,train")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="ONNX threads per worker")
    ap.add_argument("--limit", type=int, default=0, help="first N rows per split only (smoke run)")
    args = ap.parse_args(argv)

    summaries = []
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        summaries.append(harden_split(
            sp, args.in_dir, args.out_dir, args.checkpoint_dir,
            args.mined, args.workers, args.threads, args.limit,
        ))
    print("\n=== HARDENING SUMMARY ===")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
