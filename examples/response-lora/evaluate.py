"""Paired closed-set classification for a saved response.py adapter."""
import argparse
import hashlib
import json
from pathlib import Path


def metrics(truth, predicted, labels):
    matrix = [[0] * len(labels) for _ in labels]
    for gold, pred in zip(truth, predicted, strict=True):
        matrix[labels.index(gold)][labels.index(pred)] += 1
    correct = sum(row[i] for i, row in enumerate(matrix))
    scores = {labels[i]: 2 * row[i] / (sum(row) + sum(r[i] for r in matrix))
              for i, row in enumerate(matrix) if sum(row)}
    return dict(n=len(truth), correct=correct, accuracy=correct / len(truth),
                macro_f1=sum(scores.values()) / len(scores), f1=scores, matrix=matrix)


def choices(prompt, options):
    if any(len(x) != len(prompt) + 1 or x[:-1] != prompt for x in options):
        raise ValueError("Each label must append one token without changing the prefix")
    ids = [x[-1] for x in options]
    if len(set(ids)) != len(ids):
        raise ValueError("Ambiguous label tokens")
    return ids


def validate(rows, labels):
    if len(set(labels)) != len(labels) or len(labels) < 2:
        raise ValueError("Need distinct labels")
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty evaluation or duplicate ID")
    if len({r["user"].strip().casefold() for r in rows}) != len(rows):
        raise ValueError("Duplicate prompt")
    if any(r["label"] not in labels or not r["user"].strip() for r in rows):
        raise ValueError("Invalid classification example")


def encode(tok, row, prefix, labels, limit):
    turns = [{"role": role, "content": row[role]} for role in ("system", "user") if role in row]
    text = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False) + prefix
    def ids(s):
        return tok(s, add_special_tokens=False)["input_ids"]
    prompt = ids(text)
    if not prompt or len(prompt) + 1 > limit:
        raise ValueError(f"Invalid prompt length {len(prompt)} for {row['id']}")
    return prompt, choices(prompt, [ids(text + label) for label in labels])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--legacy-splits", type=Path, nargs=2, metavar=("TRAIN", "DEV"))
    args = parser.parse_args()
    meta = json.loads((args.adapter / "run.json").read_text())
    raw = args.data.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    labels = args.labels
    validate(rows, labels)
    if args.output.exists():
        parser.error("Choose a new report path")
    import torch
    import transformers
    import peft
    tok = transformers.AutoTokenizer.from_pretrained(meta["model"], local_files_only=True)
    from provenance import config_hash, recover, verify
    provenance = args.adapter / "provenance.json"
    if provenance.exists():
        info = json.loads(provenance.read_text())
    elif args.legacy_splits:
        info = recover(meta, *args.legacy_splits, tok)
    else:
        parser.error("Missing provenance. For older adapters pass --legacy-splits TRAIN DEV")
    verify(info, rows, config_hash(meta["model"]))
    samples = [encode(tok, r, args.prefix, labels, meta["limit"]) for r in rows]
    loader = transformers.AutoModelForImageTextToText if meta["visual"] else transformers.AutoModelForCausalLM
    base = loader.from_pretrained(meta["model"], local_files_only=True, dtype=torch.float32,
                                  attn_implementation="eager")
    if type(base).__name__ != meta["architecture"]:
        raise ValueError("Base architecture changed")
    model = peft.PeftModel.from_pretrained(base, args.adapter).cuda().eval()

    @torch.inference_mode()
    def predict():
        results = []
        for prompt, ids in samples:
            x = torch.tensor([prompt], device="cuda")
            scores = model(input_ids=x, use_cache=False).logits[0, -1, ids]
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Invalid logits")
            results.append(labels[scores.argmax().item()])
        return results

    with model.disable_adapter():
        reference = predict()
    tuned = predict()
    groups = {"all": list(range(len(rows)))}
    for i, row in enumerate(rows):
        if "group" in row:
            groups.setdefault("group/" + row["group"], []).append(i)
    reports = {}
    for name, preds in [("base", reference), ("adapter", tuned)]:
        reports[name] = {key: metrics([rows[i]["label"] for i in idx], [preds[i] for i in idx], labels)
                         for key, idx in groups.items()}
    result = dict(labels=labels, prefix=args.prefix, metrics=reports, model=meta["model"],
                  torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                  eval_sha256=hashlib.sha256(raw).hexdigest(),
                  adapter_sha256=hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                  predictions=[dict(id=r["id"], base=b, adapter=a)
                               for r, b, a in zip(rows, reference, tuned, strict=True)])
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
