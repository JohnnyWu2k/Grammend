"""Train a masked time classifier, then calibrate using out-of-fold margins."""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from paired.train import export
from prepare import root
from .cases import here
from .features import anchored, evidence, proposal, time_features


def load(split):
    rows = json.loads((root / f"time-{split}.json").read_text())
    h = np.load(root / f"time-{split}.npy")
    y = np.array([row["past"] for row in rows])
    assert len(h) == len(rows) and np.isfinite(h).all()
    return rows, h, y


def features(rows, hidden, scores, y):
    x, labels, eligible = [], [], []
    for r, h, s, actual in zip(rows, hidden, scores, y):
        text, start, word = r["text"], r["i"], r["word"]
        other = proposal(text, start, word)
        if not other:
            continue
        flags = time_features(text, start, word)
        x.append(evidence(h, word, other, s, flags))
        labels.append(actual)
        eligible.append(anchored(flags))
    return np.asarray(x, "f"), np.asarray(labels), np.asarray(eligible)


def fit():
    rows, h, y = load("train")
    projection = LogisticRegression(C=.02, max_iter=500, random_state=87)
    oof = np.empty(len(y))
    for train, held in StratifiedKFold(5, shuffle=True, random_state=87).split(h, y):
        projection.fit(h[train], y[train])
        oof[held] = projection.decision_function(h[held])
    projection.fit(h, y)
    x, labels, _ = features(rows, h, oof, y)
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=20,
                                            l2_regularization=2, early_stopping=False, random_state=87)
    model.fit(x, labels)
    dev, vectors, times = load("dev")
    dx, dy, mask = features(dev, vectors, projection.decision_function(vectors), times)
    margins = model.decision_function(dx) * (2 * dy - 1)
    records = []
    for cutoff in (2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8):
        records.append(dict(cutoff=cutoff, recovered=int(sum(mask & (margins >= cutoff))),
                            flags=int(sum(mask & (margins <= -cutoff)))))
    # Protect correct controls. Prefer zero new flags at the annotated development positions.
    selected = max(records, key=lambda r: (-r["flags"], r["recovered"], r["cutoff"]))
    result = dict(train=len(h), finite_train=len(x), dev=len(dev), finite_dev=len(dx),
                  anchored_dev=int(sum(mask)), grid=records, selected=selected)
    print(result)
    (here / "development.json").write_text(json.dumps(result, indent=2) + "\n")
    params = dict(coef=projection.coef_[0].tolist(), intercept=float(projection.intercept_[0]),
                  gate=export(model), cutoff=selected["cutoff"])
    (here / "time.json").write_text(json.dumps(params, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    fit()
