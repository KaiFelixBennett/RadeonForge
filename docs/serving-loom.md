# Serving a fine-tune on Strix Halo with Loom (instead of llama.cpp)

> **Field note, verified 2026-12-29** on a Ryzen AI Max+ 395 ("Strix Halo", `gfx1151`, 123 GiB unified memory),
> Arch Linux, `hrx-loom` 0.3.0 (PyPI), llama.cpp `b13368` (Vulkan build, used only as a quantizer and as the
> reference), gufo 0.44.0 / 0.45.0 (container). Serving only — **training on `gfx1151` is still unverified**
> (see [VERSIONS.md](../VERSIONS.md)).

On Strix Halo, llama.cpp is not the fastest way to serve a small model. AMD's
[Loom](https://github.com/ROCm/hrx-system) (the `hrx-loom` SDK with `loom-serve`) and
[gufo](https://github.com/gufo-org/gufo) are tuned for this APU, and both are open source.
For a **0.8 B query router** this is the difference between "fine for a side task" and
"cheap enough to call on every request":

| Engine | Model | Decode | Prefill (8k) | Notes |
|---|---|---:|---:|---|
| Loom (`loom-fun/unsloth-Qwen3.5-0.8B-loom`, Q4_K_M) | Qwen3.5-0.8B | **263 tok/s** | **13.1k tok/s** | card measurements, +15 % / +43 % over the best llama.cpp run; all correctness gates vs llama.cpp pass |
| llama.cpp ROCm/Vulkan (`b1374` / `b12211`) | same GGUF | ≈ 228 tok/s | ≈ 9.2k tok/s | from the same card, as the baseline |
| llama.cpp Vulkan `b13368`, F16 (our reference run) | a fine-tuned Qwen3.5-0.8B | ≈ 110 tok/s | — | 1.4k-token system prompt + ~95 output tokens: **0.87 s** per routing call |
| Loom, same prompt, Q4_K_M (our run) | same architecture | — | — | **0.39–0.45 s** per routing call; model registered **5 s** after start, **0.8 GiB** GTT |

## Which small Qwen models already have Loom cards

Cards under [huggingface.co/loom-fun](https://huggingface.co/loom-fun) (each is a Loom *package* built
with [loom-skills](https://github.com/loom-fun/loom-skills) from an unmodified GGUF):

| Model | Card | Quant of the source |
|---|---|---|
| Qwen3.5-0.8B | `loom-fun/unsloth-Qwen3.5-0.8B-loom` | Unsloth "Q4_K_M" (a **dynamic mix**, see below) |
| Qwen3-0.6B | `loom-fun/unsloth-Qwen3-0.6B-loom` | — |
| Qwen3-1.7B | `loom-fun/ggml-org-Qwen3-1.7B-loom` | — |
| Qwen3-4B | `loom-fun/ggml-org-Qwen3-4B-loom`, `loom-fun/unsloth-Qwen3-4B-Instruct-2507-loom` | — |
| Qwen3.6-27B | `loom-fun/ggml-org-Qwen3.6-27B-loom` | — |

Qwen3.6 and Qwen4 only exist as 35B-A3B MoE models (and Qwen4-Max); there is no small dense variant.
gufo does not load Qwen3.5 (`qwen35`) natively — in gufo a new model is a C++ *extension* with its own
kernels — but gufo **runs Loom packages**, so a Loom card serves on both engines.

## The trap: a card is bound to the exact tensor-type mix of its source GGUF

We tried the obvious shortcut: take the Loom card of the base model, quantize our fine-tune with
`llama-quantize … Q4_K_M` to the same nominal type, and drop the file into the card's `parameter/`
directory. **It does not work, and it fails silently:** `loom-serve` starts, logs nothing suspicious,
and `/v1/models` stays empty. We measured the *base* model twice under our fine-tune's name before we
noticed.

Why: the card's `.loom` programs are generated for the tensor types of *that one* GGUF. Unsloth's
"Q4_K_M" of Qwen3.5-0.8B is not llama.cpp's standard Q4_K_M mix. Comparing the two tensor by tensor:

| Tensors | Unsloth Q4_K_M (the card) | `llama-quantize … Q4_K_M` (b13368) |
|---|---|---|
| `blk.*.attn_qkv.weight` | Q8_K | Q5_K |
| `blk.*.ssm_out.weight` | Q8_K | Q6_K |
| `blk.*.ssm_alpha.weight`, `blk.*.ssm_beta.weight` | Q2_K | Q6_K |
| `blk.*.attn_v.weight` (2 of 20) | IQ2_XXS | Q8_K → IQ2_XXS in other rows |
| everything else | Q4_K | Q4_K |

74 of 320 tensors differ; the shapes are identical. And you cannot reproduce the Unsloth mix with
`llama-quantize --tensor-type …=q8_K`: in b13368 the quantizer aborts with
`ggml.c: GGML_ASSERT(result == nrows * row_size) failed` at the first Q8_K tensor (with and without an
imatrix); IQ types such as `iq2_xxs` refuse to run without `--imatrix`.

## The rule that works

1. **Export fine-tunes of small models as Q8_0.** `llama-quantize <merged-f16.gguf> <out.gguf> q8_0`
   is reproducible, needs no imatrix, and for a 0.5–4 B router the quality loss is below what our
   held-out eval could measure. (0.8 B: ≈ 0.85 GB.)
2. **Build one Loom card per base model + quant** with [loom-skills](https://github.com/loom-fun/loom-skills)
   (`loom-port-llm`, then `loom-benchmark` for the `golden` / `compare` gates; llama.cpp ROCm is only the
   reference). Do this **once**; every later fine-tune of the same base in Q8_0 drops into that card.
3. **Check the layout before you swap weights:**
   [`scripts/check_gguf_layout.py`](../scripts/check_gguf_layout.py) compares two GGUFs tensor by tensor
   (name, shape with trailing 1s normalized, type) and exits non-zero on any difference.
4. Keep llama.cpp around as the **reference** for correctness and as the **quantizer** — not as the server.

```bash
# 1) merge your LoRA (see examples/gemma4-12b-qlora/export_gguf.sh), then:
llama-quantize merged-f16.gguf router-q8_0.gguf q8_0

# 2) one-time: a Loom card for the base model in q8_0 (agent-driven, needs the hrx-loom SDK)
#    ask your agent: "port Qwen/Qwen3.5-0.8B-GGUF Q8_0 to Loom, validate against llama.cpp, report"

# 3) later fine-tunes: same base, same quant → check, then drop in
python3 scripts/check_gguf_layout.py card-weights-q8_0.gguf router-q8_0.gguf   # exit 0 = same layout
cp router-q8_0.gguf <card>/parameter/<same-file-name>.gguf
loom-serve --model=<card> --device=amdgpu:// --listen=127.0.0.1:8080
```

## Related gotchas

- **Thinking models:** Qwen3.5 thinks by default. For a router call pass
  `"chat_template_kwargs": {"enable_thinking": false}`; with llama.cpp also start `--jinja
  --reasoning-format deepseek`, otherwise the answer lands in `reasoning_content` and `content` is empty
  (we saw `finish_reason: length` with 200 empty tokens before we set the flags).
- **Registration takes a few seconds:** `loom-serve` prints `ready` before the model is listed; poll
  `/v1/models` for an `"id"`, not for `"data"` (an empty list also contains `"data"`).
- **Shared GPU:** on a Strix Halo box that also runs image or video generation, serve the router
  from the same pool that gates the big models (check GTT/VRAM and the running jobs before you start
  anything), or the router's latency numbers are worthless.
