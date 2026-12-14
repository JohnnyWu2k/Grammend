"""Learn when to propose a different verb form, using aligned EWT mask caches."""

import json

import numpy as np

from fit import W, b, data, ids, role
from gate import confidence

from .corpus import groups, here
from .model import load, prior

A = np.load("adapter.npy")
B = np.load(here / "adapter.npy")


def masked(x):
    offset = np.append(x @ B, 0.0)

    def score(w):
        t = ids(w)
        return float((W[t] @ x + b[t] if t != 100 else -12) + offset[role(w)])

    return score


def relative(scores, j):
    return [
        scores[j],
        scores[j] - max(scores[:j] + scores[j + 1 :]),
        scores[j] - min(scores),
    ]


def alternatives(w, key, score, params):
    words = groups[w]
    orig = words.index(w)
    bs = [score(v) for v in words]
    if params is not None:
        aux = prior(w, key, params)
        fs = [aux[v] for v in words]
    before = key[key.index(103) - 1]
    cue = [int(before in bucket) for bucket in cues]
    for j, v in enumerate(words):
        if j == orig:
            continue
        f = (
            relative(bs, j)
            + relative(bs, orig)
            + [
                bs[j] - bs[orig],
                j,
                orig,
                len(words),
                int(words[0] in ("is", "was")),
                int(ids(w) == 100),
                int(ids(v) == 100),
                *cue,
            ]
        )
        if params is not None:
            f += relative(fs, j) + relative(fs, orig) + [fs[j] - fs[orig]]
        yield v, f


cues = [
    {ids(w) for w in words.split()}
    for words in [
        "will would could may might can should must to did do does",
        "have has had",
        "am was is are were be been being",
        "he she it this that",
        "we you they these those",
    ]
]


def pick(w, key, score, params, model):
    return max(
        ((v, confidence(f, model)) for v, f in alternatives(w, key, score, params)),
        key=lambda z: z[1],
    )


def train():
    from sklearn.ensemble import GradientBoostingClassifier

    params = load()
    features = []
    targets = []
    excluded = {
        tuple(r["ids"])
        for split in ["dev", "test", "devscan", "testscan"]
        for r in data(split)[0]
    }
    rng = np.random.default_rng(807)
    for split in ["train", "negative", "modern"]:
        rows, H = data(split)
        for i, (row, x) in enumerate(zip(rows, H)):
            if split == "modern":
                if i % 3 != 0:
                    continue
                if row["verb"]:
                    w = row["word"]
                    row = dict(row, wrong=rng.choice([v for v in groups[w] if v != w]))
            key = tuple(row["ids"])
            if key in excluded:
                continue
            for w in [row["word"], row.get("wrong")]:
                if w not in groups:
                    continue
                for v, f in alternatives(w, key, masked(x), params):
                    features.append(f)
                    targets.append(int(v == row["word"]))
    for name, stop in [("control", -7), ("combined", None)]:
        X = np.asarray(features, dtype="f")[:, :stop]
        clf = GradientBoostingClassifier(
            n_estimators=90,
            max_depth=3,
            min_samples_leaf=30,
            learning_rate=0.075,
            random_state=42,
        ).fit(X, targets)
        rates = clf.init_.class_prior_
        out = {
            "bias": float(np.log(rates[1] / rates[0])),
            "trees": [],
            "examples": len(X),
            "positives": sum(targets),
        }
        for est in clf.estimators_[:, 0]:
            t = est.tree_
            out["trees"].append(
                [
                    [round(float(v[0, 0] * clf.learning_rate), 9)]
                    if l == -1
                    else [int(k), float(z), int(l), int(r)]
                    for v, l, r, k, z in zip(
                        t.value,
                        t.children_left,
                        t.children_right,
                        t.feature,
                        t.threshold,
                    )
                ]
            )
        assert np.allclose(
            clf.decision_function(X[::13]),
            [confidence(f, out) for f in X[::13]],
            atol=1e-6,
        )
        (here / (name + ".json")).write_text(
            json.dumps(out, separators=(",", ":")) + "\n"
        )
        print(name, X.shape, sum(targets))


if __name__ == "__main__":
    train()
