"""Recompute response-LoRA metrics and count paired changes without a GPU."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import metrics, validate


def audit(raw, report):
    if hashlib.sha256(raw).hexdigest() != report["eval_sha256"]:
        raise ValueError("Evaluation data changed")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    labels = report["labels"]
    validate(rows, labels)
    groups = {"all": []}
    for row, pred in zip(rows, report["predictions"], strict=True):
        if pred["id"] != row["id"]:
            raise ValueError("Prediction ID mismatch")
        item = row["label"], pred["base"], pred["adapter"]
        groups["all"].append(item)
        if "group" in row:
            groups.setdefault("group/" + row["group"], []).append(item)

    scores = {"base": {}, "adapter": {}}
    changes = {}
    for key, items in groups.items():
        truth, base, tuned = zip(*items, strict=True)
        scores["base"][key] = metrics(truth, base, labels)
        scores["adapter"][key] = metrics(truth, tuned, labels)
        changes[key] = {
            "gained": sum(b != t == a for t, b, a in items),
            "lost": sum(b == t != a for t, b, a in items),
            "both_correct": sum(b == t == a for t, b, a in items),
            "both_wrong": sum(b != t != a for t, b, a in items),
        }
    if scores != report["metrics"]:
        raise ValueError("Metric mismatch")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.data.read_bytes(), json.loads(args.report.read_bytes())),
            indent=2,
        )
    )
