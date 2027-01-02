"""Private run provenance. Never publish per-example hashes of sensitive data."""
import hashlib
import json
from pathlib import Path


def config_hash(model):
    return hashlib.sha256((Path(model) / "config.json").read_bytes()).hexdigest()


def fingerprints(rows):
    result = set()
    for row in rows:
        if "messages" in row:
            text, = [m["content"] for m in row["messages"] if m["role"] == "user"]
        else:
            text = row["user"]
        result.add(hashlib.sha256(text.strip().casefold().encode()).hexdigest())
    return result


def record(train, dev, config):
    a, b = fingerprints(train), fingerprints(dev)
    if a & b:
        raise ValueError("Shared training and development task")
    return dict(config_sha256=config, seen_users=sorted(a | b))


def verify(info, rows, config):
    if not info.get("seen_users") or info.get("config_sha256") != config:
        raise ValueError("Missing provenance or changed model configuration")
    if fingerprints(rows).intersection(info["seen_users"]):
        raise ValueError("Evaluation overlaps training or development")


def recover(meta, train_file, dev_file, tokenizer):
    """For legacy runs check the exact ordered encoded inputs against run.json."""
    from response import encode
    train, dev = [[json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
                  for path in (train_file, dev_file)]
    encoded = [[encode(tokenizer, r, meta["limit"]) for r in split] for split in (train, dev)]
    digest = hashlib.sha256(json.dumps(encoded).encode()).hexdigest()
    if digest != meta["encoded_rows_sha256"]:
        raise ValueError("Provided splits do not match training record")
    return record(train, dev, config_hash(meta["model"]))
