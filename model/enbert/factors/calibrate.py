"""Fit auxiliary log odds calibration only on annotated EWT training predicates."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from tense8.audit import candidates, filtered
from tense8.model import load

from .heads import features, out, tail, with_tail
from .report import aux


def margin(x, t):
    logits = with_tail(x, t) @ aux
    j = np.where(t == 1, 1, 3)
    i = np.arange(len(x))
    return logits[i, j + 1] - logits[i, j]


def pairs(d):
    rows = d[np.isin(tail[d["y"]], [1, 2, 3])]
    x = features(rows["x"])
    return margin(x, tail[rows["y"]]), rows["y"] // 4


def train():
    d = np.array(
        list(candidates("train.conllu")), dtype=[("x", "<u2", 13), ("y", "u1")]
    )
    s, y = pairs(d)
    model = LogisticRegression().fit(s[:, None], y)
    print(len(y), y.sum(), model.coef_, model.intercept_)
    report = {
        "scale": float(model.coef_[0, 0]),
        "bias": float(model.intercept_[0]),
        "train": len(y),
        "past": int(y.sum()),
    }
    for name in ["wiki_test", "books_test", "challenge", "gum"]:
        s, y = pairs(filtered() if name == "gum" else load(name))
        pred = model.predict(s[:, None])
        report[name] = {
            "total": len(y),
            "correct": int((pred == y).sum()),
            "balanced": float(np.mean([(pred[y == i] == i).mean() for i in [0, 1]])),
        }
    print(report)
    (out / "auxiliary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    train()
