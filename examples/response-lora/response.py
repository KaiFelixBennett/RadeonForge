"""Single-GPU, single-turn LoRA. Compare full and response-only projection or save an adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time


def split_example(prompt, full, limit):
    if not prompt or full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Chat template must emit an exact generation prefix and a response")
    if len(full) > limit:
        raise ValueError(f"{len(full)} tokens exceed limit {limit}; refusing to truncate labels")
    # The last prompt token predicts the first answer token.
    return full[:-1], full[len(prompt):]


def encode(tok, row, limit):
    messages = row.get("messages")
    if messages is None:
        messages = [{"role": role, "content": row[role]}
                    for role in ("system", "user", "assistant") if role in row]
    roles = [m["role"] for m in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]) or not messages[-1]["content"].strip():
        raise ValueError("Expected one user/assistant pair with an optional system message")

    def render(turns, generate):
        text = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=generate,
                                       enable_thinking=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    return split_example(render(messages[:-1], True), render(messages, False), limit)


def check_split(train, dev):
    def prompts(rows):
        return {tuple(x[:len(x) - len(y) + 1]) for x, y in rows}

    if not dev or prompts(train) & prompts(dev):
        raise ValueError("Empty validation split or shared training prompt")


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multimodal", action="store_true", help="Load image-text architecture for text-only comparison")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--require-improvement", action="store_true")
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--unsloth", action="store_true", help="Use the optional FastLanguageModel loader")
    parser.add_argument("model")
    parser.add_argument("data", type=Path)
    parser.add_argument("--limit", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block", type=int, default=256, help="Omit only whole blocks of masked positions")
    parser.add_argument("--control", action="store_true", help="Compare two full projections")
    parser.add_argument("--experimental-suffix", action="store_true", help="Train with response-only projection")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark", type=int, metavar="PAIRS")
    mode.add_argument("--train", type=Path, metavar="NEW_DIR")
    args = parser.parse_args()
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be finite and positive")
    if args.require_improvement and not args.dev:
        parser.error("--require-improvement requires --dev")
    if args.dev and not args.train:
        parser.error("--dev requires --train")
    if args.unsloth:
        import os
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        from unsloth import FastLanguageModel
    import torch
    import transformers
    import peft

    if args.block < 1:
        parser.error("--block must be positive")
    if (args.control and args.train) or (args.experimental_suffix and args.benchmark is not None):
        parser.error("--control requires benchmark and --experimental-suffix requires train")
    if not torch.version.hip or torch.cuda.mem_get_info()[0] < 16 * 1024**3:
        raise RuntimeError("This ROCm example requires at least 16 GiB free")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    transformers.set_seed(args.seed)
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = args.data.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows or (args.benchmark is not None and not 1 <= args.benchmark <= len(rows)):
        parser.error("Need at least one row per benchmark pair")
    samples = [encode(tok, row, args.limit) for row in rows[:args.benchmark]]
    dev = []
    dev_rows = []
    if args.dev:
        dev_rows = [json.loads(line) for line in args.dev.read_bytes().splitlines() if line.strip()]
        dev = [encode(tok, row, args.limit) for row in dev_rows]
        check_split(samples, dev)
    if args.train:
        from provenance import record, config_hash
        provenance = record(rows, dev_rows, config_hash(args.model))
        args.train.mkdir(parents=True, exist_ok=False)
    options = dict(local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    if args.unsloth:
        base, _ = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=args.limit, load_in_4bit=False,
            use_gradient_checkpointing=False, **options)
    else:
        loader = transformers.AutoModelForImageTextToText if args.multimodal else transformers.AutoModelForCausalLM
        base = loader.from_pretrained(args.model, **options)
    visual = [name for name, _ in base.named_modules() if name.endswith(".visual")]
    if bool(visual) != args.multimodal:
        raise ValueError(f"{type(base).__name__} visual modules {visual} disagree with --multimodal")
    transformers.set_seed(args.seed)
    model = peft.get_peft_model(base, peft.LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0, target_modules="all-linear",
        exclude_modules=r".*\.visual\..*" if visual else None, task_type="CAUSAL_LM"))
    model.cuda().train()
    params = [p for p in model.parameters() if p.requires_grad]
    meta = dict(torch=torch.__version__, hip=torch.version.hip, transformers=transformers.__version__,
                peft=peft.__version__, gpu=torch.cuda.get_device_properties(0).gcnArchName,
                model=args.model, seed=args.seed, data_sha256=hashlib.sha256(data).hexdigest(),
                rows=len(samples), limit=args.limit, control=args.control, block=args.block, experimental_suffix=args.experimental_suffix)
    init = hashlib.sha256()
    for param in params:
        init.update(param.detach().cpu().float().numpy().tobytes())
    meta["attention"] = base.config.get_text_config()._attn_implementation
    if args.unsloth:
        from importlib.metadata import version
        meta.update(unsloth=version("unsloth"), zoo=version("unsloth_zoo"))
    meta.update(lr=args.lr, architecture=type(base).__name__, visual=visual, loader="unsloth" if args.unsloth else "transformers",
                initial_sha256=init.hexdigest(), dtype=str(base.dtype),
                trainable=sum(p.numel() for p in params), dev_rows=len(dev),
                encoded_rows_sha256=hashlib.sha256(json.dumps([samples, dev]).encode()).hexdigest())
    print(json.dumps(meta), flush=True)

    @torch.no_grad()
    def validate():
        model.eval()
        total = count = 0
        for inputs, targets in dev:
            x = torch.tensor([inputs], device="cuda")
            y = torch.tensor(targets, device="cuda")
            logits = model(input_ids=x, use_cache=False).logits[0, -len(targets):]
            loss = torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            total += loss.item()
            count += len(targets)
        model.train()
        return total / count

    def backward(sample, selective):
        x, y = [torch.tensor([seq], device="cuda") for seq in sample]
        n = y.shape[1]
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        keep = n + (x.shape[1] - n) % args.block if selective else 0
        logits = model(input_ids=x, use_cache=False, logits_to_keep=keep).logits
        expected = keep or x.shape[1]
        if logits.shape[1] != expected:
            raise RuntimeError("Model did not honor logits_to_keep")
        loss = torch.nn.functional.cross_entropy(logits[0, -n:], y[0])
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        return dict(loss=loss.item(), seconds=elapsed, peak_bytes=peak)

    if args.benchmark:
        for selective in (False, True):
            backward(samples[0], selective and not args.control)
        failed = 0
        for i, sample in enumerate(samples):
            pair = {}
            for selective in (bool(i % 2), not bool(i % 2)):
                torch.manual_seed(args.seed + i)
                result = backward(sample, selective and not args.control)
                grads = [p.grad.cpu() if p.grad is not None else None for p in params]
                if not pair:
                    reference = grads
                    first = result
                else:
                    torch.testing.assert_close(result["loss"], first["loss"], rtol=1e-4, atol=1e-5)
                    differences = []
                    norms = []
                    close = True
                    maximum = 0.0
                    for a, b in zip(grads, reference):
                        if a is None and b is None:
                            continue
                        delta = a - b
                        differences.append(delta.square().sum().item())
                        norms.append(b.square().sum().item())
                        maximum = max(maximum, delta.abs().max().item())
                        close &= torch.allclose(a, b, rtol=1e-4, atol=1e-5)
                    pair.update(max_abs=maximum, relative_l2=(sum(differences) / sum(norms))**0.5,
                                close=close)
                    failed += int(not close)
                pair[("repeat" if args.control else "suffix") if selective else "full"] = result
            print(json.dumps(dict(pair=i, inputs=len(sample[0]), targets=len(sample[1]), **pair)), flush=True)
        if failed:
            raise SystemExit(f"{failed} pairs failed gradient agreement")
    else:
        opt = torch.optim.AdamW(params, lr=args.lr)
        random.Random(args.seed).shuffle(samples)
        if dev:
            meta["dev_before"] = validate()
            print(json.dumps({"dev_before": meta["dev_before"]}), flush=True)
        for i, sample in enumerate(samples):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = backward(sample, args.experimental_suffix)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            result.update(step_seconds=time.perf_counter() - started,
                          step_peak_bytes=torch.cuda.max_memory_allocated())
            print(json.dumps(dict(step=i + 1, grad_norm=norm.item(), **result)), flush=True)
        if dev:
            meta["dev_after"] = validate()
            print(json.dumps({"dev_after": meta["dev_after"]}), flush=True)
            if args.require_improvement and meta["dev_after"] >= meta["dev_before"]:
                (args.train / "rejected.json").write_text(json.dumps(meta, indent=2))
                raise SystemExit("Validation loss did not improve. Adapter withheld.")
        from safetensors.torch import load_file
        model.save_pretrained(args.train)
        weights = load_file(args.train / "adapter_model.safetensors")
        if not all(torch.isfinite(v).all() for v in weights.values()):
            raise FloatingPointError("Non-finite adapter weights")
        if not any("lora_B" in k and v.count_nonzero() for k, v in weights.items()):
            raise RuntimeError("Adapter did not learn any nonzero B weights")
        meta["verified_tensors"] = len(weights)
        print(json.dumps({"verified_tensors": len(weights)}))
        (args.train / "provenance.json").write_text(json.dumps(provenance))
        (args.train / "run.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
