"""Four shared-encoder probes. No labels are used at inference time."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from fit import data

from .examples import here, loadset

tasks = {
    "tense": {"VBP": 0, "VBZ": 0, "VBD": 1},
    "agreement": {"VBP": 0, "VBZ": 1},
    "participle": {"VBG": 0, "VBN": 1},
    "construction": {"VB": 0, "VBP": 1, "VBZ": 1, "VBD": 1, "VBG": 2, "VBN": 2},
}


def samples():
    reserved = {tuple(r["ids"]) for i, r in enumerate(loadset("modern")) if i % 3 == 0}
    reserved.update(
        tuple(r["ids"])
        for p in (
            "train",
            "negative",
            "externalmasks",
            "dev",
            "test",
            "devscan",
            "testscan",
            "tense",
        )
        for r in loadset(p)
    )
    masks = {}
    for part in ("modern", "headextra", "matched", "dialogue"):
        rows, X = data(part)
        masks.update((tuple(r["ids"]), x) for r, x in zip(rows, X))
    seen = set()
    for row in loadset("labels") + loadset("matched") + loadset("dialogue"):
        key = tuple(row["ids"])
        if key not in reserved and key in masks and key not in seen:
            seen.add(key)
            yield row, masks[key]


def fit():
    rows = list(samples())
    weights = []
    bias = []
    stats = {}
    from collections import Counter

    for task, labels in tasks.items():
        selected = [
            (r, x)
            for r, x in rows
            if r["tag"] in labels
            and (task == "tense" or r["genre"] not in ("matched", "dialogue"))
        ]
        X = np.stack([x for r, x in selected])
        y = np.array([labels[r["tag"]] for r, x in selected])
        m = LogisticRegression(C=0.003, max_iter=400).fit(X, y)
        weights.extend(m.coef_)
        bias.extend(m.intercept_)
        stats[task] = {
            "classes": np.bincount(y).tolist(),
            "sources": dict(Counter(r["genre"] for r, x in selected)),
        }
        print(task, len(X), m.n_iter_, flush=True)
    np.savez(
        here / "heads.npz", W=np.array(weights, dtype="f"), b=np.array(bias, dtype="f")
    )
    (here / "training.json").write_text(
        json.dumps({"unique": len(rows), "tasks": stats}, indent=2) + "\n"
    )


if __name__ == "__main__":
    fit()
