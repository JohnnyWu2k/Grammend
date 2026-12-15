"""Compare calibrated past vs present on exactly the same PUD examples."""

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from fiction.fuse import masked
from fiction.tense import prepare
from fit import data

from .examples import here
from .rank import weights


def design(rows, X):
    f = []
    y = []
    W, b = weights()
    for r, x in zip(rows, X):
        present, past = (
            (r["other"], r["word"]) if r["past"] else (r["word"], r["other"])
        )
        score = masked(x)
        f.append([score(past) - score(present), W[0] @ x + b[0]])
        y.append(int(r["past"]))
    return np.asarray(f), np.asarray(y)


def train():
    rows, H = data("modern")
    index = {tuple(r["ids"]): i for i, r in enumerate(rows) if i % 3 == 0}
    selected = [r for r in prepare(True) if tuple(r["ids"]) in index]
    X, y = design(selected, H[[index[tuple(r["ids"])] for r in selected]])
    out = {"count": len(y)}
    for name, cols in [("control", 1), ("specialists", 2)]:
        m = LogisticRegression(C=1).fit(X[:, :cols], y)
        out[name] = {"bias": float(m.intercept_[0]), "weights": m.coef_[0].tolist()}
    (here / "blend.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


def test():
    m = json.loads((here / "blend.json").read_text())
    X, y = design(*data("tense"))
    scores = {"tense_only": X[:, 1]}
    for name in ["control", "specialists"]:
        w = m[name]["weights"]
        scores[name] = X[:, : len(w)] @ w + m[name]["bias"]
    result = {"size": len(y), "past": int(y.sum())}
    for name, s in scores.items():
        hit = (s > 0) == y
        result[name] = {
            "hits": int(hit.sum()),
            "past_hits": int(hit[y == 1].sum()),
            "present_hits": int(hit[y == 0].sum()),
        }
    print(result)
    (here / "pud.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "test":
        test()
