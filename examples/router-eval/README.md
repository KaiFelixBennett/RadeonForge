# Router eval: held-out queries, honest before/after

The running example in RadeonForge is a **query router**: a small model that reads a query plus a
system prompt and returns a small JSON decision (here: a retrieval level and a query type). The
numbers that decide whether a fine-tune is worth serving come from an **evaluation set**. This
folder is the smallest honest one.

## The rule: never score on queries that are printed in the prompt

Router prompts carry worked examples ("Query: … → Level 2, Confidence 0.9"). An **unfine-tuned**
model does not need to understand the task to answer those — it copies the example, including the
confidence. Field note, 2026-12-29, Qwen3.5-0.8B:

| Eval set | Base model (not fine-tuned) | Fine-tuned router |
|---|---|---|
| 10 queries, **7 of them examples from the prompt** | 9/10 "correct", confidences identical to the examples | — |
| **12 held-out queries** (this folder) | valid JSON **9/12**, level **8/12**, type 7/12 | valid JSON **12/12**, level **10/12**, type 9/12 |

On the contaminated set the base model looked ready to ship. On held-out data it was a 60–67 %
router that emitted broken JSON a quarter of the time — and the fine-tune's real effect (valid JSON
every time, two more levels right) only became visible there.

## What is here

| File | Purpose |
|---|---|
| `heldout_queries.jsonl` | 12 generic queries for a three-level retrieval router (0 = document overview, 1 = chapter, 2 = detail chunks; types `overview`, `specific`, `deep_dive`, `search`, `comparison`). None of them is in any prompt we used. **Replace them with queries from your own domain** — but keep them out of your prompt. |
| `check_heldout.py` | Fails if any eval query appears verbatim in the prompt file you are about to serve. Run it before every eval. |
| `eval_router.py` | Scores a model behind an OpenAI-compatible endpoint: JSON validity, exact level and type match, wall time. Writes JSON for a before/after table. Works with Loom, llama.cpp, Ollama. |

## How to run

```bash
# 0) your prompt and your held-out set — then make sure they don't overlap
python3 check_heldout.py --prompt my_system_prompt.txt --queries heldout_queries.jsonl

# 1) start the server you want to measure (Loom …)
loom-serve --model=<card> --device=amdgpu:// --listen=127.0.0.1:8080
python3 eval_router.py --endpoint http://127.0.0.1:8080 --prompt my_system_prompt.txt \
    --queries heldout_queries.jsonl --label "base, Loom q8_0" --json-out base.json

# 2) … and the reference (llama.cpp) on the same set
python3 eval_router.py --endpoint http://127.0.0.1:8081 --prompt my_system_prompt.txt \
    --queries heldout_queries.jsonl --label "fine-tuned, llama.cpp f16" --json-out finetuned.json
```

## Reading the numbers

- **Valid JSON first.** A router that answers in the wrong shape is a 0 % router for the app, whatever
  the level says. This is where small fine-tunes gain the most (9/12 → 12/12 above).
- **Labels are a judgement.** Our expected levels follow the prompt's own rules; a few disagreements
  ("list all authors" — document metadata or a content search?) are arguable. Write the rule into the
  prompt, then label by the rule, and keep the labeller the same across runs.
- **Wall time is per call**, with a ~1.4k-token prompt, on a quiet GPU. If something else is running
  on the same card, the time is noise.
- 12 queries tell you *whether* the fine-tune changed behaviour. They do not give you a percentage you
  can quote to two digits. Grow the set (50–100 held-out) before you tune on it.
