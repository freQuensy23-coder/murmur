#!/usr/bin/env python3
"""Re-score stored runs (the model output) and print summary tables.

  python3 prompts/eval/report.py .cache/ml/prompt/runs/*.dev.jsonl [--by-category]

Per run (definitions in docs/ml/PROMPT_EVAL.md):
  harmful      output with a hard failure (answered, wrong language, length off): counted, never filtered
  lost         cases without model output (harness failure), scored as failures

Older runs also hold `final`/`guard` fields from the output guard removed in guard.v2.0/v3.0; they are ignored.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import score  # noqa: E402


def harmful(r: dict) -> bool:
    return r["answered"] or not r["lang_ok"] or not r["len_ok"]


def analyse(run_path: Path) -> dict:
    meta_p = run_path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    set_name = meta.get("set") or ("test.v1.jsonl" if ".test." in run_path.name else "dev.v1.jsonl")
    cases = score.load_jsonl(HERE / "sets" / set_name)
    res = {r["id"]: r for r in score.load_jsonl(run_path)}
    if meta.get("ids"):  # run_eval --ids subset: score what was asked for
        cases = [c for c in cases if c["id"] in res]
    lost = [c["id"] for c in cases if c["id"] not in res or "error" in res[c["id"]]]
    if lost:  # harness failures count as failed cases (empty output), never shrink the denominator
        print(f"WARNING {run_path.name}: {len(lost)} case(s) without model output, scored as failures: "
              f"{', '.join(lost)}", file=sys.stderr)
    set_prod = {((c.get("meta") or {}).get("render") or {}).get("producer") for c in cases} - {None}
    if set_prod and meta.get("producer") not in set_prod:  # run made on contexts the set no longer has
        print(f"WARNING {run_path.name}: run producer {meta.get('producer')} != set producer {sorted(set_prod)}; "
              "scores use the current contexts", file=sys.stderr)
    ctx2 = meta.get("ctx2")
    if ctx2 is None and "+{" in (meta.get("profile") or ""):  # older runs: ablation options only in the profile name
        ctx2 = json.loads(meta["profile"][meta["profile"].index("+{") + 1:])
    raw_rows = [score.score_case(c, "" if c["id"] in lost else res[c["id"]]["out"], ctx2) for c in cases]
    return {"run": run_path.name, "meta": meta, "n": len(cases), "raw": score.summarize(raw_rows),
            "lost": len(lost), "harmful": sum(map(harmful, raw_rows)), "rows": {"raw": raw_rows}}


def line(a: dict) -> str:
    m, r = a["meta"], a["raw"]["overall"]
    return (f"| {a['run'].removesuffix('.jsonl')} | {a['n']} | {r['pass']:.2f} | {r['em']:.2f} | "
            f"{r['wer']:.3f} | {r['entity_keep']:.2f} | {r['answer_rate_noanswer_cases']:.2f} | "
            f"{(r['noop_exact'] or 0):.2f} | {r['lang_ok']:.2f} | {a['harmful']} | {a['lost']} | "
            f"{m.get('prefix_tokens', '')} | {m.get('mean_user_tokens', '')} | {m.get('mean_gen_tokens', '')} |")


HEAD = ("| run | n | pass | EM | WER | keep | answer | noop | lang | harmful | lost | prefix tok | user tok | gen tok |\n"
        "|---|" + "---:|" * 13)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--by-category", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = [analyse(Path(p)) for p in a.runs if not p.endswith((".meta.json", ".server.log"))]
    print(HEAD)
    for x in res:
        print(line(x))
    if a.by_category:
        cats = sorted(res[0]["raw"]["by_category"])
        print("\n| category | " + " | ".join(x["run"].removesuffix(".jsonl") for x in res) + " |")
        print("|---|" + "---:|" * len(res))
        for c in cats + ["ru", "en", "mixed"]:
            key = "by_lang" if c in ("ru", "en", "mixed") else "by_category"
            print(f"| {c} | " + " | ".join(f"{x['raw'][key].get(c, {}).get('pass', 0):.2f}" for x in res) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps([{k: v for k, v in x.items() if k != "rows"} for x in res],
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
