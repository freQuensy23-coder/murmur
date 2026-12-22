"""Review findings of PR #21 (dataset v3): mined term habits, GigaAM share, context_resolution siblings."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

from ml.data import recheck as RC
from ml.data.synth import build as B
from ml.data.synth import channel as CH

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "ml" / "roundtrip" / "samples" / "mined" / "fixture"
BASE_CTX = {"v": 2, "app": {"package": "com.slack", "label": "Slack", "category": "work_chat"},
            "field": {"kind": "message", "before_cursor": ""}, "language": {"asr": "ru"}}


def test_term_habits_read_every_term_manglings_file_like_noise_model(tmp_path):
    # NoiseModel.load globs term_manglings*.jsonl; the channel's term habits must come from the same files
    whole = CH.Channel(str(FIXTURE))
    assert whole._habits
    split = tmp_path / "mined"
    shutil.copytree(FIXTURE, split)
    lines = (split / "term_manglings.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    half = len(lines) // 2
    (split / "term_manglings.jsonl").write_text("".join(lines[:half]), encoding="utf-8")
    (split / "term_manglings.v3.jsonl").write_text("".join(lines[half:]), encoding="utf-8")
    assert CH.Channel(str(split))._habits == whole._habits


def _ctc_share(models: list[str]) -> float:
    ch = CH.Channel(None)
    ch.models = lambda lang: list(models)
    picks = [ch.pick_model("ru", random.Random(seed)) for seed in range(4000)]
    return sum(p.startswith("gigaam-v3-e2e-ctc") for p in picks) / len(picks)


def test_absent_gigaam_model_share_is_not_given_to_its_sibling():
    others = ["whisper-small", "parakeet-tdt-0.6b-v3", "t-one"]
    # both present: 10 % fixed + a quarter of the remaining 50 % uniform pick
    both = _ctc_share(["gigaam-v3-e2e-rnnt@onnx-int8", "gigaam-v3-e2e-ctc@onnx-int8"] + others)
    assert abs(both - (0.10 + 0.50 / 5)) < 0.03
    # RNNT absent: CTC keeps its 10 % (+ uniform 90 % / 4), not RNNT's 40 % on top
    only_ctc = _ctc_share(["gigaam-v3-e2e-ctc@onnx-int8"] + others)
    assert abs(only_ctc - (0.10 + 0.90 / 4)) < 0.03


def test_context_resolution_needs_sibling_distractors_on_screen():
    sc = {"category": "context_resolution", "spoken_terms": [{"text": "Qwen3.8 Max"}],
          "distractors": ["Qwen3.7 Max"]}
    target = "Проверил Qwen3.8 Max вчера."
    no_sib = BASE_CTX | {"screen": {"lines": [{"text": "Release notes: Qwen3.8 Max"}]}}
    assert B.rule_failure(sc, no_sib, target) == ("distractor_not_readable", "Qwen3.7 Max")
    with_sib = BASE_CTX | {"screen": {"lines": [{"text": "Release notes: Qwen3.8 Max"},
                                                {"text": "Previous: Qwen3.7 Max"}]}}
    assert B.rule_failure(sc, with_sib, target) is None

    meta = {"entities": ["Qwen3.8 Max"], "distractors": ["Qwen3.7 Max"]}
    assert RC.rule_errors({"category": "context_resolution", "meta": meta, "ctx": no_sib}) == [
        "context_resolution:distractor_not_shown:Qwen3.7 Max"]
    assert RC.rule_errors({"category": "context_resolution", "meta": meta, "ctx": with_sib}) == []
