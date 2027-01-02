"""Predict a JSONL batch with a frozen model and saved head."""
import argparse
import json
from pathlib import Path

from head import config_hash, digest, extract, read


def verify(meta, config, head):
    if config != meta["config_sha256"] or head != meta["head_sha256"]:
        raise ValueError("Model configuration or saved classifier changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    rows = read(args.inputs)
    texts = [row["user"] for row in rows]
    if not texts or not all(t.strip() for t in texts) or args.batch < 1:
        parser.error("Expected nonempty inputs and positive batch size")
    meta = json.loads((args.run / "selection.json").read_text())
    path = args.run / "head.safetensors"
    verify(meta, config_hash(meta["model"]), digest(path))
    import torch
    from safetensors.torch import load_file
    state = load_file(path)
    x = extract(meta["model"], texts, args.batch, meta["limit"])
    z = (x - state["center"]) / state["scale"]
    logits = torch.nn.functional.linear(z, state["weight"], state["bias"])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits")
    with args.output.open("x") as out:
        for i, index in enumerate(logits.argmax(1).tolist()):
            print(json.dumps(dict(row=i, label=meta["labels"][index])), file=out)


if __name__ == "__main__":
    main()
