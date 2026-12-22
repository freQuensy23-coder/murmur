"""Review fix (PR #21): a run on the hard-terms set alone must not measure the general ship gates on hard rows."""
from __future__ import annotations

import json

from ml.eval import contract, run_eval


def _row(rid: str) -> dict:
    return {
        "id": rid, "lang": "ru", "category": "context_resolution", "source": "sim", "split": "test",
        "ctx": {"v": 2, "app": {"package": "com.slack", "label": "Slack", "category": "work_chat"},
                "field": {"kind": "message", "before_cursor": ""},
                "screen": {"lines": [{"text": "Testing Qwen3.8 Max today"}]}},
        "transcript": "проверил квен три восемь макс вчера",
        "target": "Проверил Qwen3.8 Max вчера.",
        "meta": {"entities": ["Qwen3.8 Max"], "distractors": [], "check": {"keep": ["Qwen3.8 Max"]}},
    }


def test_hard_only_run_leaves_general_gates_without_data(tmp_path):
    rows = [_row(f"hard-{i}") for i in range(20)]
    hard_path = tmp_path / "hard_test.jsonl"
    contract.write_jsonl(hard_path, rows)
    ev = tmp_path / "hard_only"
    ev.mkdir()
    contract.write_jsonl(ev / "predictions.jsonl", [{"id": r["id"], "out": r["target"]} for r in rows])
    (ev / "report.json").write_text(json.dumps({"info": {
        "model": "/workspace/runs/x/gguf/x-Q4_0.gguf", "data": [str(hard_path)], "split": None,
        "system": "finetuned.v2", "template": "qwen3.5", "backend": "gguf", "label": "hard_only"}}))
    assert run_eval.main(["--rescore", str(ev)]) == 0
    rep = json.loads((ev / "report.json").read_text())

    acc = {r["gate"]: r for r in rep["hard_term_gates"]["gates"]}["Hard-term accuracy"]
    assert acc["n"] == 20 and acc["status"] == "PASS"
    for container in (rep["gates"], rep["guarded"]["gates"]):
        assert list(container["scopes"]) == ["overall"]
        assert {r["status"] for r in container["scopes"]["overall"]} == {"NO_DATA"}
        assert all(r["n"] == 0 for r in container["scopes"]["overall"])
        assert container["verdict"] == "INCOMPLETE"
