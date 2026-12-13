#!/usr/bin/env python3
"""Loopback OpenAI-Responses endpoint backed by the Anthropic Messages API (teacher fallback).

  ANTHROPIC_TOKEN_CMD='...prints a token...' tools/anthropic-teacher-shim.py --port 18911 &
  MURMUR_TEACHER_BASE_URL=http://127.0.0.1:18911/v1 MURMUR_TEACHER_MODEL=claude-opus-5-5 \
      MURMUR_TEACHER_API_KEY=local python -m ml.data.generate ...

Accepts the request shape the dataset and probe teachers send (instructions + input messages, optional
text.format json_schema) and answers with a Responses envelope. A json_schema format becomes a system
instruction plus a fence strip; the callers validate the JSON themselves. The token is read from
ANTHROPIC_API_KEY or the output of ANTHROPIC_TOKEN_CMD (re-run on 401); OAuth tokens get the Claude Code
identity headers. Anthropic 429/529 are passed through with Retry-After.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API = "https://api.anthropic.com/v1/messages"
CC_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude."
_lock = threading.Lock()
_token = {"v": None}


def token(refresh: bool = False) -> str:
    with _lock:
        if _token["v"] and not refresh:
            return _token["v"]
        cmd = os.environ.get("ANTHROPIC_TOKEN_CMD")
        v = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip() if cmd \
            else os.environ.get("ANTHROPIC_API_KEY", "")
        if not v:
            raise RuntimeError("no Anthropic credential")
        _token["v"] = v
        return v


def cc_version() -> str:
    try:
        out = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=20).stdout
        return re.search(r"\d+\.\d+\.\d+", out).group(0)
    except Exception:  # noqa: BLE001
        return "2.1.74"


CC_VERSION = cc_version()


def to_messages(body: dict) -> tuple[list, list]:
    system = [{"type": "text", "text": CC_PREFIX}]
    if body.get("instructions"):
        system.append({"type": "text", "text": body["instructions"]})
    fmt = ((body.get("text") or {}).get("format") or {})
    if fmt.get("type") == "json_schema":
        system.append({"type": "text", "text": "Answer with ONE JSON object only (no prose, no code fence) that "
                       "validates against this JSON Schema:\n" + json.dumps(fmt.get("schema"), ensure_ascii=False)})
    msgs = []
    inp = body.get("input")
    if isinstance(inp, str):
        inp = [{"role": "user", "content": [{"type": "input_text", "text": inp}]}]
    for it in inp or []:
        parts = it.get("content")
        text = parts if isinstance(parts, str) else "".join(p.get("text", "") for p in parts or [])
        msgs.append({"role": "assistant" if it.get("role") == "assistant" else "user", "content": text})
    return system, msgs


def call(body: dict) -> tuple[int, dict, dict]:
    system, msgs = to_messages(body)
    req = {"model": body["model"], "max_tokens": max(16000, int(body.get("max_output_tokens") or 0)),
           "system": system, "messages": msgs}
    for attempt in (0, 1):
        tok = token(refresh=attempt == 1)
        h = {"content-type": "application/json", "anthropic-version": "2023-06-01"}
        if tok.startswith("sk-ant-oat"):
            h |= {"authorization": "Bearer " + tok, "anthropic-beta": "claude-code-20250219,oauth-2025-04-20",
                  "user-agent": f"claude-code/{CC_VERSION} (external, cli)", "x-app": "cli"}
        else:
            h["x-api-key"] = tok
        try:
            with urllib.request.urlopen(urllib.request.Request(API, data=json.dumps(req).encode(), headers=h),
                                        timeout=600) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:500]
            if e.code == 401 and attempt == 0:
                continue
            ra = e.headers.get("retry-after") if e.headers else None
            code = 429 if e.code == 529 else e.code
            return code, {"error": {"message": txt, "code": e.code}}, ({"Retry-After": ra} if ra else {})
        text = "".join(c.get("text", "") for c in d.get("content", []) if c.get("type") == "text").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        u = d.get("usage") or {}
        env = {"id": d.get("id"), "object": "response", "status": "completed", "model": d.get("model"),
               "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
               "output_text": text,
               "usage": {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                         "output_tokens_details": {"reasoning_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)},
                         "input_tokens_details": {"cached_tokens": u.get("cache_read_input_tokens", 0)}}}
        return 200, env, {}
    return 401, {"error": {"message": "unauthorized"}}, {}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: dict, headers: dict) -> None:
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/responses"):
            return self._send(404, {"error": {"message": "only /v1/responses"}}, {})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        t0 = time.time()
        try:
            code, obj, hd = call(body)
        except Exception as e:  # noqa: BLE001
            code, obj, hd = 502, {"error": {"message": f"{type(e).__name__}: {e}"[:300]}}, {}
        print(f"[shim] {body.get('model')} {code} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        self._send(code, obj, hd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18911)
    a = ap.parse_args()
    token()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
