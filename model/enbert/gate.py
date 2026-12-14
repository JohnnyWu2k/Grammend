import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from confidence import novelty
from fit import W, b, choices, data, ids, lex, role, roles
from prepare import pieces, vocab


@lru_cache(None)
def word_info(w, v):
    return [
        len(w),
        len(v) - len(w),
        len(pieces(w)),
        novelty(w),
        novelty(v),
        int(w in lex),
        int(v in vocab),
        int(w[0] == v[0]),
        int(w[-1] == v[-1]),
        int(sorted(w) == sorted(v)),
        int(bool(re.search(r"(.)\1", w))),
        int(w.endswith(("s", "ed", "ing", "er", "ly"))),
        int(w.rstrip("s") in lex),
        int(v in roles),
    ]


def candidate(w, x, A):
    opts = choices(w)
    if not opts:
        return
    offset = np.append(x @ A, 0.0)

    def score(v):
        t = ids(v)
        return float((W[t] @ x + b[t] if t != 100 else -12) + offset[role(v)])

    ranked = sorted(opts, key=score, reverse=True)
    v = ranked[0]
    if v == w:
        return
    sv = score(v)
    sw = score(w) if w in opts else -12.0
    runner = score(ranked[1]) if len(ranked) > 1 else -12.0
    return v, [sv, sw, sv - sw, sv - runner, len(opts), *word_info(w, v)]


def confidence(features, model):
    f = np.asarray(features, dtype="f")
    value = model["bias"]
    for tree in model["trees"]:
        n = tree[0]
        while len(n) > 1:
            n = tree[n[2] if f[n[0]] <= n[1] else n[3]]
        value += n[0]
    return value


if __name__ == "__main__":
    from sklearn.ensemble import GradientBoostingClassifier

    A = np.load("adapter.npy")
    X = []
    Y = []

    def add(w, x, target):
        c = candidate(w, x, A)
        if c:
            v, f = c
            X.append(f)
            Y.append(int(v == target))

    excluded = {
        tuple(r["ids"])
        for split in ["dev", "test", "devscan", "testscan"]
        for r in data(split)[0]
    }
    for part in ["train", "negative"]:
        rows, H = data(part)
        for r, x in zip(rows, H):
            if tuple(r["ids"]) in excluded:
                continue
            add(r["word"], x, r["word"])
            if "wrong" in r:
                add(r["wrong"], x, r["word"])
    clf = GradientBoostingClassifier(
        n_estimators=75,
        max_depth=3,
        min_samples_leaf=20,
        learning_rate=0.08,
        random_state=42,
    ).fit(X, Y)
    model = {
        "bias": float(clf.init_.class_prior_[1] / clf.init_.class_prior_[0]),
        "trees": [],
        "examples": {"accept": sum(Y), "reject": len(Y) - sum(Y)},
    }
    model["bias"] = float(np.log(model["bias"]))
    for estimator in clf.estimators_[:, 0]:
        t = estimator.tree_
        model["trees"].append(
            [
                [round(float(v[0, 0] * clf.learning_rate), 9)]
                if l == -1
                else [int(j), float(th), int(l), int(r)]
                for v, l, r, j, th in zip(
                    t.value, t.children_left, t.children_right, t.feature, t.threshold
                )
            ]
        )
    assert np.allclose(
        clf.decision_function(X[:300]),
        [confidence(f, model) for f in X[:300]],
        atol=1e-6,
    )
    Path("gate.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    print(model["examples"])
