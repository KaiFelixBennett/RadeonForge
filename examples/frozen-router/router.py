"""Extract private local features or compare small classification heads."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np


def validate(rows, n):
    texts = []
    for row in rows:
        for key in ("text", "label"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key}")
        texts.append(" ".join(row["text"].split()))
    if len(set(texts)) != len(rows):
        raise ValueError("Duplicate input")
    labels = {r["label"] for r in rows[:n]}
    if len(labels) < 2 or labels != {r["label"] for r in rows[n:]}:
        raise ValueError("Need matching classes on train and dev")


def digest(texts):
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def extract(args, texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, padding_side="right"
    )
    model = AutoModel.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    kind = model.config.model_type
    if kind == "qwen3_5":
        model = model.language_model
    elif kind not in {"gte", "qwen3"}:
        raise ValueError("Unsupported encoder")
    model.eval().to(args.device)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vec = []
    with torch.inference_mode():
        for start in range(0, len(order), args.batch):
            batch = [texts[i] for i in order[start : start + args.batch]]
            inputs = tok(batch, padding=True, return_tensors="pt").to(args.device)
            mask = inputs["attention_mask"]
            if mask.size(1) > args.limit:
                raise ValueError("Input exceeds limit, refusing truncation")
            h = model(
                input_ids=inputs["input_ids"], attention_mask=mask
            ).last_hidden_state
            if kind == "gte":
                pooled = h[:, 0]
            elif kind == "qwen3":
                pooled = h[torch.arange(len(batch), device=h.device), mask.sum(1) - 1]
            else:
                pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vec.append(torch.nn.functional.normalize(pooled.float()).cpu())
    features = torch.cat(vec).numpy()[np.argsort(order)]
    check(features, len(texts))
    with args.output.open("xb") as f:
        np.savez(
            f, x=features, encoder=kind, inputs=digest(texts), revision=args.revision
        )
    print(kind, features.shape)


def check(x, size):
    if (
        x.ndim != 2
        or len(x) != size
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Invalid features")


def read_cache(path, texts):
    with np.load(path, allow_pickle=False) as data:
        if str(data["inputs"]) != digest(texts):
            raise ValueError("Cache does not match these ordered texts")
        x = data["x"]
        check(x, len(texts))
        return x, {"encoder": str(data["encoder"]), "revision": str(data["revision"])}


def paired(truth, before, after, classes):
    for values in (truth, before, after):
        if (
            values.ndim != 1
            or values.shape != truth.shape
            or values.dtype.kind not in "iu"
            or np.any(values < 0)
            or np.any(values >= len(classes))
        ):
            raise ValueError("Expected aligned integer class indices")

    def counts(mask):
        old = before[mask] == truth[mask]
        new = after[mask] == truth[mask]
        return {
            "both_correct": int((old & new).sum()),
            "gained": int((~old & new).sum()),
            "lost": int((old & ~new).sum()),
            "both_wrong": int((~old & ~new).sum()),
        }

    return {
        "total": counts(slice(None)),
        "by_class": {label: counts(truth == i) for i, label in enumerate(classes)},
    }


def score(cache, rows, n):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier

    texts = [r["text"] for r in rows]
    x, meta = read_cache(cache, texts)
    classes, y = np.unique([r["label"] for r in rows], return_inverse=True)
    train = y[:n]
    if np.bincount(train).min() < 4:
        raise ValueError("Need four training examples per class")
    folds = list(StratifiedKFold(4, shuffle=True, random_state=42).split(x[:n], train))

    def fit(features, idx, name):
        labels = train[idx]
        counts = np.bincount(labels)
        weights = np.sqrt(len(idx) / (len(classes) * counts[labels]))
        if name == "linear":
            clf = LogisticRegression(alpha=0.1, max_iter=1000)
        else:
            clf = MLPClassifier(
                hidden_layer_sizes=(64,),
                solver="lbfgs",
                alpha=0.1,
                random_state=42,
                max_iter=500,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return clf.fit(features[idx], labels, sample_weight=weights)

    def assess(a, b):
        return {
            "correct": int((a == b).sum()),
            "n": len(a),
            "macro_f1": float(f1_score(a, b, average="macro")),
            "matrix": confusion_matrix(a, b, labels=np.arange(len(classes))).tolist(),
        }

    scores = {}
    for name in ("linear", "mlp"):
        pred = np.empty_like(train)
        try:
            for t, v in folds:
                pred[v] = fit(x, t, name).predict(x[v])
        except ConvergenceWarning:
            scores[name] = {"excluded": "did not converge"}
            continue
        scores[name] = assess(train, pred)
    eligible = [name for name, result in scores.items() if "macro_f1" in result]
    if not eligible:
        raise ValueError("No converged candidates")
    winner = max(eligible, key=lambda key: scores[key]["macro_f1"])
    clf = fit(x, np.arange(n), winner)
    pred = clf.predict(x[n:])
    dev = assess(y[n:], pred)
    report = {
        **meta,
        "data": digest(rows),
        "classes": classes.tolist(),
        "cv": scores,
        "selected": winner,
        "dev": dev,
    }
    return report, y[n:], pred


def compare(args, rows, n):
    report, truth, pred = score(args.cache, rows, n)
    if getattr(args, "baseline", None):
        baseline, _, old = score(args.baseline, rows, n)
        report["baseline"] = baseline
        report["paired"] = paired(truth, old, pred, report["classes"])
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("extract")
    p.add_argument("model", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=1024)
    p = sub.add_parser("compare")
    p.add_argument("cache", type=Path)
    p.add_argument("--baseline", type=Path, help="Reference encoder cache")
    args = parser.parse_args()
    train, dev = (
        [json.loads(l) for l in path.read_text().splitlines()]
        for path in (args.train, args.dev)
    )
    rows = train + dev
    validate(rows, len(train))
    if args.action == "extract":
        extract(args, [r["text"] for r in rows])
    else:
        compare(args, rows, len(train))


if __name__ == "__main__":
    main()
