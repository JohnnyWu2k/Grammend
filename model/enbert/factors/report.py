"""Evaluate fully masked predictions and missing-first-auxiliary predictions separately."""

import json
from functools import lru_cache

import numpy as np

from tense8.audit import filtered
from tense8.evaluate import forms, opposite, run, vocab
from tense8.model import load

from .context import adjacent
from .heads import features, out, prefix, tail, with_tail

with np.load(out / "heads.npz") as f:
    time, aspect, aux = [f[k] for k in ["time", "aspect", "aux"]]
with np.load(out / "context.npz") as f:
    weights, bias = f["weights"], f["bias"]


def joint(x, context=0):
    t = x @ time
    t[:, 1] += context
    return (t[:, :, None] + (x @ aspect)[:, None, :]).reshape(len(x), 12)


@lru_cache(40000)
def signal(w, key):
    i = key.index(103)
    base = "be" if w in opposite else forms[w][0]
    ids = (
        ([0] * 6 + list(key[1:i]))[-6:]
        + (list(key[i + 1 : -1]) + [0] * 6)[:6]
        + [vocab.get(base, 100)]
    )
    x = features(np.array([ids]))
    ctx = adjacent(key)
    z = joint(x, float(ctx @ weights + bias) if any(ctx) else 0)[0]
    return float(z[4] - z[0])


def evaluate(d):
    x = features(d["x"])
    y = d["y"]
    pred = joint(x).argmax(1)
    first = (with_tail(x, tail[y]) @ aux).argmax(1)
    ambiguous = np.isin(tail[y], [1, 2, 3])
    return {
        "n": len(y),
        "time": int(((x @ time).argmax(1) == y // 4).sum()),
        "aspect": int(((x @ aspect).argmax(1) == y % 4).sum()),
        "joint": int((pred == y).sum()),
        "support": np.bincount(y, minlength=12).tolist(),
        "correct": np.bincount(y[pred == y], minlength=12).tolist(),
        "aux_ambiguous": int(ambiguous.sum()),
        "aux_hits": int(((first == prefix[y]) & ambiguous).sum()),
        "aux_present_baseline": int((ambiguous & (y < 4)).sum()),
    }


if __name__ == "__main__":
    report = {s: evaluate(load(s)) for s in ["wiki_test", "books_test", "challenge"]}
    report["gum"] = evaluate(filtered())
    print(report, flush=True)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    run(signal, out)
