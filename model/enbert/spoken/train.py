"""Learn conversational edits; blend frozen paired scores without retraining on evaluation rows."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from gate import confidence
from paired.train import collect, export, folder, load, read, report, tune

from .corpus import here


def ranker():
    return json.loads((folder / "model.json").read_text())


def predict(model, x):
    return np.array([confidence(f, model) for f in x])


def sample():
    x, m = load("spoken-train")
    orig, info = load("train")
    groups = np.random.default_rng(825).choice(len(read("train")), 1350, replace=False)
    keep = np.isin(info[:, 1], groups)
    details = {
        "dialogues": len(read("spoken-train")),
        "written": len(groups),
        "spoken_candidates": len(x),
        "written_candidates": int(keep.sum()),
    }
    assert len(x) > keep.sum()
    return np.vstack((x, orig[keep])), np.concatenate((m[:, 3], info[keep, 3])), details


def train():
    x, y, details = sample()
    print(details, flush=True)
    baseline = ranker()
    dev = {}
    for part in ("dev", "spoken-dev"):
        d, m = load(part)
        dev[part] = (d, m, read(part), predict(baseline, d))
    record = []
    best = None
    for leaves, steps, positive in [(15, 125, 1), (31, 160, 1), (15, 160, 3)]:
        clf = HistGradientBoostingClassifier(
            max_iter=steps,
            max_leaf_nodes=leaves,
            min_samples_leaf=25,
            learning_rate=0.08,
            l2_regularization=2,
            early_stopping=False,
            random_state=123,
        ).fit(x, y, sample_weight=np.where(y, positive, 1))
        new = {part: clf.decision_function(d) for part, (d, *_) in dev.items()}
        for weight in [0.25, 0.5, 0.75, 1.0]:
            cubes = {
                part: collect(prev * (1 - weight) + weight * new[part], m, len(rows))
                for part, (_, m, rows, prev) in dev.items()
            }
            # Same clean flag budget and threshold optimizer as paired.
            policy = {"review": tune(cubes["dev"], 35)}
            stats = {
                part: report(cube, dev[part][2], policy)["review"]
                for part, cube in cubes.items()
            }
            main = stats["dev"]["all"]
            oral = stats["spoken-dev"]["all"]
            info = {
                "leaves": leaves,
                "steps": steps,
                "positive_weight": positive,
                "mix": weight,
                "policy": policy,
                "metrics": stats,
            }
            record.append(info)
            print(
                leaves,
                positive,
                weight,
                main["hits"],
                main["flags"],
                oral["hits"],
                oral["flags"],
                flush=True,
            )
            # Keep both corpora under 3% where feasible; break ties on strict hits.
            rank = (
                oral["flags"] <= 10,
                main["hits"] + oral["hits"],
                main["strict"] + oral["strict"],
                -main["flags"] - oral["flags"],
            )
            if best is None or rank > best:
                best = rank
                winner = export(clf)
                winner.update(mix=weight, policy=policy)
                selected = len(record) - 1
    for part, (d, m, rows, prev) in dev.items():
        scores = prev * (1 - winner["mix"]) + winner["mix"] * predict(winner, d)
        assert (
            report(collect(scores, m, len(rows)), rows, winner["policy"])["review"]
            == record[selected]["metrics"][part]
        )
    prior = {
        p: report(collect(prev, m, len(rows)), rows, baseline["policy"])["review"][
            "all"
        ]
        for p, (_, m, rows, prev) in dev.items()
    }
    results = {
        "sampling": details,
        "previous": prior,
        "selected": selected,
        "settings": record,
    }
    (here / "development.json").write_text(json.dumps(results, indent=2) + "\n")
    (here / "model.json").write_text(json.dumps(winner, separators=(",", ":")) + "\n")
    print(selected, prior, flush=True)


if __name__ == "__main__":
    train()
