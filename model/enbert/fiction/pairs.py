"""Forced-choice tense benchmark. Input to the scorer is always ordered present, past."""

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from fit import W, b, data, ids, role

from .corpus import context, groups, here, token
from .fuse import A, masked
from .model import forward, load
from .tense import prepare


def design(rows, X):
    features = []
    labels = []
    inputs = []
    for r, x in zip(rows, X):
        present, past = (
            (r["other"], r["word"]) if r["past"] else (r["word"], r["other"])
        )
        lemma = groups[present][0]
        inputs.append([*context(r["ids"]), token(lemma), 2])
        score = masked(x)

        def previous(w, x=x):
            return float(W[ids(w)] @ x + b[ids(w)] + x @ A[:, role(w)])

        features.append(
            [previous(past) - previous(present), score(past) - score(present)]
        )
        labels.append(int(r["past"]))
    logits = forward(np.asarray(inputs), load("tense"))[-1]
    return np.column_stack([features, logits[:, 1] - logits[:, 0]]), np.asarray(labels)


def fit():
    rows, X = data("modern")
    index = {tuple(r["ids"]): i for i, r in enumerate(rows) if i % 3 == 0}
    selected = [r for r in prepare(True) if tuple(r["ids"]) in index]
    h = X[[index[tuple(r["ids"])] for r in selected]]
    f, y = design(selected, h)
    report = {"calibration": len(y)}
    for name, cols in [("control", [1]), ("combined", [1, 2])]:
        m = LogisticRegression(C=1).fit(f[:, cols], y)
        report[name] = {
            "columns": cols,
            "weights": m.coef_[0].tolist(),
            "bias": float(m.intercept_[0]),
        }
    print(report)
    (here / "blend.json").write_text(json.dumps(report, indent=2) + "\n")


def test():
    model = json.loads((here / "blend.json").read_text())
    f, y = design(*data("tense"))
    scores = {"previous": f[:, 0], "current": f[:, 1], "fiction": f[:, 2]}
    for name in ["control", "combined"]:
        p = model[name]
        scores[name] = f[:, p["columns"]] @ p["weights"] + p["bias"]
    results = {"size": len(y), "past": int(y.sum())}
    for name, z in scores.items():
        hit = (z > 0) == y
        results[name] = {
            "total_hits": int(hit.sum()),
            "past_hits": int(hit[y == 1].sum()),
            "present_hits": int(hit[y == 0].sum()),
        }
    print(results)
    (here / "pud.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    else:
        test()
