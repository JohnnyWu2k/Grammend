"""Compare otherwise identical rankers with and without grammatical probes."""

import json
from functools import lru_cache

import numpy as np
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from fiction.corpus import groups, lex
from fiction.fuse import cues, masked, relative
from fit import data, ids
from gate import confidence

from .examples import here, loadset

forms = dict(groups)
# First compare person/number within a tense. Score changes to tense separately.
opposite = {"is": "was", "are": "were", "am": "was", "was": "is", "were": "are"}
tags = {}
for v in lex:
    if v["base"] == "be":
        continue
    for w in v.values():
        tags.setdefault(
            w,
            [
                j
                for j, k in enumerate(["base", "third", "past", "participle", "ing"])
                if v[k] == w
            ],
        )


@lru_cache
def weights():
    with np.load(here / "heads.npz") as m:
        return m["W"], m["b"]


def probabilities(x):
    W, b = weights()
    z = W @ x + b
    past, singular, pp = expit(z[:3])
    bare, finite, part = softmax(z[3:])
    return np.array(
        [
            bare,
            finite * (1 - past) * (1 - singular),
            finite * (1 - past) * singular,
            finite * past,
            part * pp,
            part * (1 - pp),
        ]
    )


def support(w, p):
    if w in ["is", "are", "am", "was", "were"]:
        return p[{"is": 2, "am": 1, "are": 1, "was": 3, "were": 3}[w]]
    return sum(float(p[j + 1]) for j in tags[w]) + (
        float(p[0]) if 0 in tags[w] else 0.0
    )


def features(w, key, x):
    words = forms[w]
    i = words.index(w)
    score = masked(x)
    s = [score(c) for c in words]
    p = probabilities(x)
    values = [float(np.log(max(support(v, p), 1e-7))) for v in words]
    left = key[key.index(103) - 1]
    cue = [int(left in b) for b in cues]
    for j, v in enumerate(words):
        if i == j:
            continue
        common = (
            relative(s, j)
            + relative(s, i)
            + [
                s[j] - s[i],
                j,
                i,
                len(words),
                int(w in ["is", "are", "am", "was", "were"]),
                int(ids(w) == 100),
                int(ids(v) == 100),
                *cue,
            ]
        )
        extra = (
            relative(values, j)
            + relative(values, i)
            + [values[j] - values[i], *p.tolist()]
        )
        yield v, common + extra


def choose(w, key, x, model):
    winner = max(
        ((v, confidence(f, model)) for v, f in features(w, key, x)), key=lambda z: z[1]
    )
    # Preserve the subject when changing tense. Require confident evidence before
    # changing an otherwise grammatical 'be' construction.
    if w in opposite:
        v = opposite[w]
        score = masked(x)
        margin = score(v) - score(w)
        if model["probes"]:
            probs = probabilities(x)
            tense = np.log((probs[3] + 1e-6) / (probs[1] + probs[2] + 1e-6))
            margin = 0.8 * margin + 0.2 * float(
                tense if w in ["is", "am", "are"] else -tense
            )
        if margin > 4 and winner[1] < 0:
            return v, margin - 3.5
    return winner


def train():
    rng = np.random.default_rng(922)
    excluded = {
        tuple(r["ids"])
        for s in ["externalmasks", "dev", "test", "devscan", "testscan", "tense"]
        for r in loadset(s)
    }
    feats = []
    labels = []
    for part in ["train", "negative", "modern"]:
        rows, H = data(part)
        for i, (row, x) in enumerate(zip(rows, H)):
            key = tuple(row["ids"])
            if key in excluded or (part == "modern" and i % 3):
                continue
            w = row["word"]
            if w not in forms:
                continue
            examples = [w]
            if row.get("verb") or row.get("kind") == "verb":
                examples.append(rng.choice([v for v in forms[w] if v != w]))
            for observed in examples:
                for v, f in features(observed, key, x):
                    feats.append(f)
                    labels.append(int(v == w))
    for name, stop in [("control", 18), ("specialists", None)]:
        X = np.array(feats, dtype="f")[:, :stop]
        m = HistGradientBoostingClassifier(
            max_iter=90,
            max_leaf_nodes=9,
            min_samples_leaf=55,
            l2_regularization=3,
            learning_rate=0.075,
            early_stopping=False,
            random_state=37,
        ).fit(X, labels)
        result = {
            "probes": name == "specialists",
            "training_pairs": len(X),
            "positive": sum(labels),
            "bias": float(m._baseline_prediction[0, 0]),
            "trees": [],
        }
        for (t,) in m._predictors:
            result["trees"].append(
                [
                    [float(n["value"])]
                    if n["is_leaf"]
                    else [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                    for n in t.nodes
                ]
            )
        assert np.allclose(m.decision_function(X), [confidence(f, result) for f in X])
        (here / (name + ".json")).write_text(
            json.dumps(result, separators=(",", ":")) + "\n"
        )
        print(name, X.shape, sum(labels), flush=True)


if __name__ == "__main__":
    train()
