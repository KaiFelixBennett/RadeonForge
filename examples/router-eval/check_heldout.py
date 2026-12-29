#!/usr/bin/env python3
"""check_heldout.py — fail if any evaluation query also appears in the system prompt.

Why: a router prompt usually carries a few worked examples ("Query: … → Level 2"). A base
model that has not been fine-tuned happily *copies* those examples, so an eval set that reuses
them scores the base model far above its real ability and hides what the fine-tune changed.

    python3 check_heldout.py --prompt system_prompt.txt --queries heldout_queries.jsonl

Exit 0: no query from the eval set appears in the prompt (case-insensitive, whitespace-normalized).
Exit 1: contamination found — the offending queries are listed; remove them or write new ones.

Field note 2026-12-29: our first routing eval reused 7 of the 10 queries that were printed in the
prompt as examples. The base model scored 9/10 "correct" with the examples' exact confidences.
On 12 genuinely held-out queries the same base model scored 9/12 valid JSON, 8/12 levels right.
"""
from __future__ import annotations

import argparse
import json
import re
import sys


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", required=True, help="the system prompt file you will serve")
    ap.add_argument("--queries", required=True, help="eval set, one JSON object per line with a 'query' field")
    ap.add_argument("--field", default="query")
    a = ap.parse_args()
    prompt = norm(open(a.prompt, encoding="utf-8").read())
    bad = []
    n = 0
    for line in open(a.queries, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n += 1
        q = norm(str(json.loads(line)[a.field]))
        if q and q in prompt:
            bad.append(q)
    if bad:
        print(f"CONTAMINATED: {len(bad)} of {n} eval queries appear verbatim in the prompt:")
        for q in bad:
            print("  - " + q)
        print("Write held-out queries that the prompt does not contain.")
        return 1
    print(f"held-out OK: none of the {n} eval queries appears in the prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
