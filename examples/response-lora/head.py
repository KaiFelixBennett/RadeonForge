"""Frozen causal model and reusable linear classification head."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate import metrics
from provenance import config_hash, record


def rows_from(rows, field):
    texts = [r["user"] for r in rows]
    labels = [json.loads(r["assistant"])[field] if field else r["label"] for r in rows]
    if not texts or any(not isinstance(s, str) or not s.strip() for s in texts + labels):
        raise ValueError("Need nonempty user texts and string labels")
    return texts, labels


def weights(counts, exponent):
    if min(counts) <= 0:
        raise ValueError("Missing training class")
    return [n ** -exponent for n in counts]


def rank(result):
    return result["macro_f1"], result["correct"], -result["epoch"]


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(model, texts, batch, limit):
    import torch
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    if any(not x or len(x) > limit for x in ids):
        raise ValueError("Empty or over-limit token sequence")
    net = transformers.AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
    net = net.base_model.cuda().eval()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    vectors = []
    with torch.no_grad():
        for start in range(0, len(order), batch):
            part = [ids[i] for i in order[start:start + batch]]
            x = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in part], batch_first=True).cuda()
            lengths = torch.tensor([len(s) for s in part], device=x.device)
            mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
            h = net(input_ids=x, attention_mask=mask.long(), use_cache=False).last_hidden_state
            v = (h.float() * mask.unsqueeze(-1)).sum(1) / lengths[:, None]
            if not torch.isfinite(v).all():
                raise FloatingPointError("Non-finite features")
            vectors.append(v.cpu())
            if start % (batch * 10) == 0:
                print("encoded", start + len(part), flush=True)
    return torch.cat(vectors)[torch.argsort(torch.tensor(order))]


def fit(x, targets, dev, labels, output):
    import torch
    from safetensors.torch import load_file, save_file
    n = len(targets)
    y = torch.tensor([labels.index(s) for s in targets])
    counts = y.bincount(minlength=len(labels)).tolist()
    center = x[:n].mean(0)
    scale = x[:n].std(0, unbiased=False).clamp_min(1e-5)
    x = (x - center) / scale
    best = None
    history = []

    def score(head):
        with torch.no_grad():
            logits = head(x[n:])
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite scores")
            preds = [labels[i] for i in logits.argmax(1).tolist()]
        return metrics(dev, preds, labels)

    for lr in (.001, .01):
        for power in (0., .5, 1.):
            torch.manual_seed(42)
            head = torch.nn.Linear(x.size(1), len(labels))
            opt = torch.optim.AdamW(head.parameters(), lr=lr)
            w = torch.tensor(weights(counts, power), dtype=x.dtype)
            for epoch in range(1, 61):
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(head(x[:n]), y, weight=w)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                opt.step()
                if epoch % 5:
                    continue
                result = dict(lr=lr, power=power, epoch=epoch, **score(head))
                history.append(result)
                if best is None or rank(result) > rank(best):
                    best = result
                    state = {k: v.clone() for k, v in head.state_dict().items()}
    path = output / "head.safetensors"
    save_file(dict(center=center, scale=scale, **state), path)
    saved = load_file(path)
    head.load_state_dict({k: saved[k] for k in ("weight", "bias")})
    if score(head)["matrix"] != best["matrix"]:
        raise RuntimeError("Reload mismatch")
    return dict(counts=counts, best=best, history=history, head_sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field", help="Label key inside JSON assistant responses")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch must be positive")
    train, dev = read(args.train), read(args.dev)
    info = record(train, dev, config_hash(args.model))
    texts, targets = rows_from(train, args.field)
    extra, gold = rows_from(dev, args.field)
    labels = sorted(set(targets))
    if len(labels) < 2 or set(labels) != set(gold):
        parser.error("Train and dev must cover the same two or more classes")
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    torch.set_num_threads(2)
    x = extract(args.model, texts + extra, args.batch, args.limit)
    results = fit(x, targets, gold, labels, args.output)
    results.update(model=args.model, config_sha256=info["config_sha256"], labels=labels,
                   train_sha256=digest(args.train), dev_sha256=digest(args.dev),
                   torch=torch.__version__, transformers=transformers.__version__,
                   batch=args.batch, limit=args.limit, field=args.field, shape=list(x.shape), seed=42)
    (args.output / "provenance.json").write_text(json.dumps(info))
    (args.output / "selection.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["best"]))


if __name__ == "__main__":
    main()
