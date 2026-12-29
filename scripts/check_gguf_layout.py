#!/usr/bin/env python3
"""check_gguf_layout.py — compare the tensor layout of two GGUF files.

A Loom card (and any engine that compiles kernels per tensor type) is bound to the
exact tensor-type mix of the GGUF it was built from. Before you drop a fine-tune into
an existing card's parameter directory, make sure the two files agree tensor by tensor:

    python3 scripts/check_gguf_layout.py card-source.gguf your-finetune.gguf

Exit 0: identical layout (same tensor names, same shapes, same ggml types).
Exit 1: differences found (listed on stdout).
Exit 2: a file could not be read as GGUF.

Reads only the GGUF header (metadata + tensor infos), not the weights, so it works on
multi-GB files in under a second. Standard library only; shapes are compared with
trailing 1s removed (llama-quantize writes 4-D shapes, some exporters write 2-D).

Verified 2026-12-29 against Qwen3.5-0.8B GGUFs (an Unsloth dynamic Q4_K_M vs a
llama-quantize Q4_K_M: 74 of 320 tensors differ — see docs/serving-loom.md).
"""
from __future__ import annotations

import os
import struct
import sys
from collections import Counter

# ggml tensor type ids → names (subset that appears in the wild; unknown ids print as "type<N>")
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q5_0", 5: "Q5_1", 6: "Q8_0", 7: "Q8_1",
    8: "Q2_K", 9: "Q3_K", 10: "Q4_K", 11: "Q5_K", 12: "Q6_K", 13: "Q8_K", 14: "IQ2_XXS",
    15: "IQ2_XS", 16: "IQ3_XXS", 17: "IQ1_S", 18: "IQ4_NL", 19: "IQ3_S", 20: "IQ2_S",
    21: "IQ4_XS", 26: "F64", 27: "IQ1_M", 28: "BF16", 29: "TQ1_0", 30: "TQ2_0", 34: "TQ1_1",
    35: "TQ2_1", 39: "MXFP4",
}


def _u(fmt: str, f) -> int:
    return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]


def _str(f) -> str:
    return f.read(_u("Q", f)).decode("utf-8", "replace")


def _skip(f, t: int) -> None:
    """Skip one metadata value of gguf metadata type t."""
    if t in (0, 1, 7):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t == 8:
        _str(f)
    elif t == 9:  # array
        et, n = _u("I", f), _u("Q", f)
        for _ in range(n):
            _skip(f, et)
    elif t in (10, 11, 12):
        f.read(8)
    else:
        raise ValueError(f"unknown gguf metadata type {t}")


def read_layout(path: str) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Return {tensor_name: (ggml_type_id, shape_without_trailing_ones)}."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file (bad magic)")
        _u("I", f)  # version
        n_tensors, n_kv = _u("Q", f), _u("Q", f)
        for _ in range(n_kv):
            _str(f)
            _skip(f, _u("I", f))
        layout: dict[str, tuple[int, tuple[int, ...]]] = {}
        for _ in range(n_tensors):
            name = _str(f)
            n_dims = _u("I", f)
            dims = [_u("Q", f) for _ in range(n_dims)]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            layout[name] = (_u("I", f), tuple(dims))
            _u("Q", f)  # offset
    return layout


def compare(a: dict, b: dict) -> list[str]:
    problems: list[str] = []
    for name in sorted(set(a) - set(b)):
        problems.append(f"only in A: {name} ({GGML_TYPES.get(a[name][0], a[name][0])})")
    for name in sorted(set(b) - set(a)):
        problems.append(f"only in B: {name} ({GGML_TYPES.get(b[name][0], b[name][0])})")
    for name in sorted(set(a) & set(b)):
        ta, da = a[name]
        tb, db = b[name]
        if da != db:
            problems.append(f"shape differs: {name} {da} vs {db}")
        elif ta != tb:
            problems.append(f"type differs:   {name} {GGML_TYPES.get(ta, ta)} vs {GGML_TYPES.get(tb, tb)}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    try:
        a = read_layout(argv[1])
        b = read_layout(argv[2])
    except (OSError, ValueError, struct.error) as e:
        print(f"cannot read: {e}", file=sys.stderr)
        return 2
    for label, p, layout in (("A", argv[1], a), ("B", argv[2], b)):
        types = Counter(GGML_TYPES.get(t, str(t)) for t, _ in layout.values())
        size = os.path.getsize(p) / 2**20
        print(f"{label}: {len(layout)} tensors, {size:.0f} MiB — {dict(types.most_common(6))}  ({p})")
    problems = compare(a, b)
    if problems:
        print(f"LAYOUT DIFFERS: {len(problems)} difference(s)")
        for line in problems[:40]:
            print("  " + line)
        if len(problems) > 40:
            print(f"  … {len(problems) - 40} more")
        return 1
    print("LAYOUT IDENTICAL: same tensors, shapes and types — safe to swap into the card")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
