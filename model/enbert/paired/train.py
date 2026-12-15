"""Fit a correction/keep ranker, selecting thresholds solely on development sentences."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate import summary
from gate import confidence
from prepare import root

from .features import folder
from .prepare_pairs import read


def load(part):
    with np.load(root / ("pairs-" + part + ".npz")) as f:
        return f["x"], f["m"]


def export(model):
    trees = []
    for (t,) in model._predictors:
        trees.append(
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
    return {"bias": float(model._baseline_prediction[0, 0]), "trees": trees}


def collect(scores, meta, n):
    # One highest-scoring candidate per observed token. Preserve input order on ties.
    order = np.argsort(-scores, kind="stable")
    _, index = np.unique(meta[order, 0], return_index=True)
    best = order[index]
    _, row, side, correct, group = meta[best].T
    cube = np.full((n, 3, 3), -1e6)
    np.maximum.at(cube, (row, side * (2 - correct), group), scores[best])
    return cube


def masks(v):
    return int.from_bytes(np.packbits(v).tobytes(), "big")


def tune(cube, limit):
    # Each threshold may spend one more clean sentence. Search the joint flag budget.
    options = []
    for group in cube.transpose(2, 0, 1):
        flags = group[:, 0]
        candidates = np.unique(flags[flags > -1e6])[::-1][: limit + 1]
        cuts = (candidates + 1e-8).tolist() + [-1000.0]
        bins = []
        for t in cuts:
            f, h, e = map(masks, (group >= t).T)
            if f.bit_count() <= limit:
                bins.append((t, f, h, e))
        options.append(bins)
    result = (-1, -1, -100000)
    for a, f, h, e in options[0]:
        for b, g, i, j in options[1]:
            fg = f | g
            if fg.bit_count() > limit:
                break
            for c, k, l, m in options[2]:
                cost = (fg | k).bit_count()
                if cost > limit:
                    break
                found = h | i | l
                rank = (found.bit_count(), (found & ~(e | j | m)).bit_count(), -cost)
                if rank > result:
                    result = rank
                    thresholds = [a, b, c]
    return thresholds


def report(cube, rows, policy):
    return {
        name: summary(
            [(r["kind"], *v) for r, v in zip(rows, (cube - t).max(axis=2))], 0
        )
        for name, t in policy.items()
    }


def train():
    x, m = load("train")
    d, meta = load("dev")
    rows = read("dev")
    best = None
    experiments = []
    for leaves, steps, minsize in [(7, 110, 45), (15, 125, 30), (25, 140, 20)]:
        clf = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=steps,
            max_leaf_nodes=leaves,
            min_samples_leaf=minsize,
            l2_regularization=2,
            early_stopping=False,
            random_state=75,
        ).fit(x, m[:, 3])
        margins = clf.decision_function(d)
        cube = collect(margins, meta, len(rows))
        policy = {
            name: tune(cube, budget)
            for name, budget in [("review", int(0.029 * len(rows))), ("relaxed", 98)]
        }
        metrics = report(cube, rows, policy)
        info = {
            "leaves": leaves,
            "steps": steps,
            "minsize": minsize,
            "policy": policy,
            "dev": metrics,
        }
        experiments.append(info)
        stats = metrics["review"]["all"]
        print(leaves, stats, metrics["relaxed"]["all"], flush=True)
        rank = (stats["hits"], stats["strict"], -stats["flags"])
        if best is None or rank > best:
            winner = export(clf)
            assert np.allclose(
                margins[::7], [confidence(f, winner) for f in d[::7]], atol=1e-7
            )
            winner.update(policy=policy, leaves=leaves)
            best = rank
    (folder / "model.json").write_text(json.dumps(winner, separators=(",", ":")) + "\n")
    (folder / "development.json").write_text(
        json.dumps(
            {
                "comparisons": len(x),
                "positives": int(m[:, 3].sum()),
                "selected": winner["leaves"],
                "experiments": experiments,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    train()
