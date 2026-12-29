#!/usr/bin/env python3
"""eval_router.py — score a query router against a held-out set (OpenAI-compatible endpoint).

Works with any server that speaks /v1/chat/completions: Loom (`loom-serve`), llama.cpp
(`llama-server --jinja --reasoning-format deepseek`), Ollama, vLLM …

    python3 eval_router.py --endpoint http://127.0.0.1:8080 \
        --prompt system_prompt.txt --queries heldout_queries.jsonl [--label "base q8_0"]

Per query the model gets the system prompt plus "Analyze this query:\\n<query>\\n\\nReturn JSON only."
(adjust --template if your app words it differently) and must return JSON with `target_level` and
`query_type`. Reported: JSON validity, exact level match, exact type match, wall time (median).
Run check_heldout.py first; a contaminated set makes the numbers meaningless.

Thinking is switched off via chat_template_kwargs when the server accepts it (--no-template-kwargs
turns that off). Temperature 0. Output is also written as JSON (--json-out) for before/after tables.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request


def api(endpoint: str, path: str, body=None, timeout: float = 120.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse_json(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--prompt", required=True, help="system prompt file, exactly as served")
    ap.add_argument("--queries", required=True, help="jsonl with query/level/type per line")
    ap.add_argument("--template", default="Analyze this query:\n{q}\n\nReturn JSON only.")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--label", default="model")
    ap.add_argument("--no-template-kwargs", action="store_true", help="do not send chat_template_kwargs")
    ap.add_argument("--json-out", help="write per-query results to this file")
    a = ap.parse_args()

    system = open(a.prompt, encoding="utf-8").read()
    queries = [json.loads(l) for l in open(a.queries, encoding="utf-8") if l.strip()]
    try:
        models = api(a.endpoint, "/v1/models", timeout=10)["data"]
    except OSError as e:  # URLError is an OSError
        print(f"endpoint not reachable: {a.endpoint} ({e})", file=sys.stderr)
        return 2
    if not models:
        print("no model registered at this endpoint (for Loom: poll until /v1/models has an id)", file=sys.stderr)
        return 2
    model = models[0]["id"]
    print(f"--- {a.label}  ({model} @ {a.endpoint})")
    rows, ok, lv, ty, walls = [], 0, 0, 0, []
    for q in queries:
        body = {"model": model, "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": a.template.format(q=q["query"])}],
                "max_tokens": a.max_tokens, "temperature": 0, "stream": False}
        if not a.no_template_kwargs:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        r = api(a.endpoint, "/v1/chat/completions", body)
        wall = time.time() - t0
        ch = r["choices"][0]
        text = ch["message"].get("content") or ""
        j = parse_json(text)
        walls.append(wall)
        level_ok = type_ok = False
        got_level = got_type = None
        if j is not None:
            ok += 1
            try:
                got_level = int(j.get("target_level"))
            except (TypeError, ValueError):
                got_level = j.get("target_level")
            got_type = j.get("query_type")
            level_ok, type_ok = (got_level == q["level"]), (got_type == q["type"])
            lv += level_ok
            ty += type_ok
        mark = "ok " if (level_ok and type_ok) else ("   " if j is not None else "BAD")
        print(f"  {mark} {wall:5.2f}s  level {got_level}/{q['level']}  type {got_type}/{q['type']}  | {q['query'][:60]}")
        rows.append({"query": q["query"], "expected": {"level": q["level"], "type": q["type"]},
                     "got": {"level": got_level, "type": got_type}, "json": j is not None,
                     "wall_s": round(wall, 3), "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                     "raw": text[:300]})
    n = len(queries)
    walls.sort()
    print(f"  => {a.label}: valid JSON {ok}/{n}, level {lv}/{n}, type {ty}/{n}, median {walls[len(walls)//2]:.2f}s")
    if a.json_out:
        json.dump({"label": a.label, "model": model, "endpoint": a.endpoint, "n": n,
                   "valid_json": ok, "level": lv, "type": ty, "rows": rows},
                  open(a.json_out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
