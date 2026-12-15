"""Learn the temporal evidence in adjacent sentences, without seeing the target sentence."""

import json
import re
from functools import lru_cache

import numpy as np
from sklearn.linear_model import LogisticRegression

from tense8.grammar import forms, root, spans, tokens, vocab
from tense8.natural import novels

from .heads import out

past = {v["past"] for v in forms.values() if v["past"] != v["base"]}
present = {v["third"] for v in forms.values()}
groups = [
    past,
    present,
    {"was", "were", "did", "had"},
    {"is", "am", "are", "does", "do", "have", "has"},
    {"formerly", "last", "earlier", "yesterday", "ago", "previously"},
    {
        "today",
        "now",
        "every",
        "often",
        "usually",
        "currently",
        "always",
        "daily",
        "each",
    },
    {"tomorrow", "future", "next", "will"},
]


@lru_cache(maxsize=40000)
def signals(words):
    return tuple(int(any(w in g for w in words)) for g in groups) + (
        int(any(w.endswith("ed") for w in words)),
        int(any(re.fullmatch(r"(?:19|20)\d\d", w) for w in words)),
    )


def features(prev, nxt):
    return signals(tuple(prev[-32:])) + signals(tuple(nxt[:32]))


def books(split, limit):
    seen = set()
    for paragraph in novels(split):
        sentences = [tokens(s) for s in re.split(r"(?<=[.!?])\s+", paragraph)]
        if len(sentences) < 2:
            continue
        for j, s in enumerate(sentences):
            p = sentences[j - 1] if j else []
            n = sentences[j + 1] if j + 1 < len(sentences) else []
            for a, b, base, label in spans(s):
                if label not in (0, 4):
                    continue
                key = tuple(p[-8:] + ["|"] + s[:a] + ["*"] + s[b:] + ["|"] + n[:8])
                if key in seen:
                    continue
                seen.add(key)
                yield features(p, n), int(label == 4)
                break
            if len(seen) >= limit:
                return


rev = {v: k for k, v in vocab.items()}


def adjacent(key):
    i = key.index(103)
    l = [rev[k] for k in key[1:i]]
    r = [rev[k] for k in key[i + 1 : -1]]
    left = [j for j, w in enumerate(l) if w in ".!?"]
    right = [j for j, w in enumerate(r) if w in ".!?"]
    prev = l[(left[-2] + 1 if len(left) > 1 else 0) : left[-1]] if left else []
    nxt = r[right[0] + 1 : (right[1] if len(right) > 1 else None)] if right else []
    return features(prev, nxt)


def dialogue(part):
    for r in json.loads((root / (part + ".json")).read_text()):
        yield adjacent(r["ids"]), int(r["tag"] == "VBD")


def train():
    natural = list(books("train", 150000))
    paired = list(dialogue("dialogue"))
    x, y = zip(*(natural + paired))
    model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(
        x, y, sample_weight=[1] * len(natural) + [10] * len(paired)
    )
    np.savez(out / "context.npz", weights=model.coef_[0], bias=model.intercept_[0])
    report = {"books": len(natural), "dialogue": len(paired)}
    for name, rows in [
        ("novels", books("holdout", 10000)),
        ("dialogue", dialogue("dialogue_eval")),
    ]:
        x, y = zip(*rows)
        y = np.array(y)
        hit = model.predict(x) == y
        report[name + "_test"] = {
            "n": len(y),
            "hits": int(hit.sum()),
            "past": int(y.sum()),
            "balanced_accuracy": float(np.mean([hit[y == k].mean() for k in [0, 1]])),
        }
        if name == "dialogue":
            report[name + "_test"]["both"] = int(hit.reshape(-1, 2).all(1).sum())
    print(report)
    (out / "context.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train()
