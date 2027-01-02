"""Cross-fitted teacher probabilities for an offline frozen-encoder comparison."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from router import digest, read_cache, validate


def linear(x, y, soft=None):
    k = int(y.max()) + 1
    weight = np.sqrt(len(y) / (k * np.bincount(y)[y]))
    if soft is not None:
        if (
            soft.shape != (len(y), k)
            or (soft < 0).any()
            or not np.allclose(soft.sum(1), 1)
        ):
            raise ValueError("Invalid teacher distribution")
        weight = (weight[:, None] * (0.75 * np.eye(k)[y] + 0.25 * soft)).ravel()
        x = np.repeat(x, k, axis=0)
        y = np.tile(np.arange(k), len(y))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return LogisticRegression(alpha=0.1, max_iter=1000).fit(
            x, y, sample_weight=weight
        )


def teacher(texts, encoders, y, t, v, mode):
    blocks = []
    if mode != "semantic":
        for analyzer, ngram in (("char_wb", (2, 5)), ("word", (1, 2))):
            tf = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngram,
                sublinear_tf=True,
                dtype=np.float32,
            )
            tf.fit([texts[i] for i in t])
            blocks.append(tf.transform(texts))
    if mode != "lexical":
        blocks.extend(encoders)
    x = hstack(blocks, format="csr") if mode != "semantic" else np.hstack(blocks)
    return linear(x[t], y[t]).predict_proba(x[v])


def experiment(texts, student, encoders, y, n):
    if np.bincount(y[:n]).min() < 4:
        raise ValueError("Need four training examples per class")

    def assess(pred):
        return {
            "correct": int((pred == y[n:]).sum()),
            "n": len(pred),
            "macro_f1": float(f1_score(y[n:], pred, average="macro")),
            "matrix": confusion_matrix(y[n:], pred).tolist(),
        }

    result = {}
    for mode in ("lexical", "semantic", "hybrid"):
        p = teacher(texts, encoders, y[:n], np.arange(n), np.arange(n, len(y)), mode)
        result[mode] = assess(p.argmax(1))
    soft = np.zeros((n, len(np.unique(y[:n]))))
    for t, v in StratifiedKFold(4, shuffle=True, random_state=42).split(
        student[:n], y[:n]
    ):
        soft[v] = teacher(texts[:n], [x[:n] for x in encoders], y[:n], t, v, "hybrid")
    for name, target in (("direct", None), ("transfer", soft)):
        result[name] = assess(linear(student[:n], y[:n], target).predict(student[n:]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "dev", "output", "student"):
        parser.add_argument(key, type=Path)
    parser.add_argument("teachers", nargs="+", type=Path)
    args = parser.parse_args()
    train, dev = (
        [json.loads(l) for l in p.read_text().splitlines()]
        for p in (args.train, args.dev)
    )
    rows = train + dev
    validate(rows, len(train))
    texts = [r["text"] for r in rows]
    labels, y = np.unique([r["label"] for r in rows], return_inverse=True)
    data = [read_cache(p, texts) for p in [args.student, *args.teachers]]
    results = experiment(texts, data[0][0], [x for x, _ in data[1:]], y, len(train))
    report = {
        "data": digest(rows),
        "classes": labels.tolist(),
        "models": [m for _, m in data],
        "results": results,
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
