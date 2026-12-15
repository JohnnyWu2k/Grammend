"""Learn contextual edits and compare shared vs dedicated auxiliary score offsets."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from paired.train import collect, export, read, report, tune
from spoken.corpus import here as spoken
from spoken.train import predict, ranker

from .features import enriched, here, sample


def prior_models():
    return ranker(), json.loads((spoken / "model.json").read_text())


def prior_scores(x, base, voice):
    return (1 - voice["mix"]) * predict(base, x) + voice["mix"] * predict(voice, x)


def margins(old, new, x, weight, offset):
    return (1 - weight) * old + weight * new + offset * x[:, 78]


def train():
    x, y, sampling = sample()
    print(sampling, flush=True)
    base, voice = prior_models()
    dev = {}
    for part in ["dev", "spoken-dev"]:
        d, m = enriched(part)
        dev[part] = (d, m, read(part), prior_scores(d, base, voice))
    records = []
    best = None
    for leaves, steps, positive in [(15, 180, 2), (31, 160, 1)]:
        clf = HistGradientBoostingClassifier(
            max_iter=steps,
            max_leaf_nodes=leaves,
            min_samples_leaf=25,
            learning_rate=0.075,
            l2_regularization=3,
            early_stopping=False,
            random_state=18,
        ).fit(x, y, sample_weight=np.where(y, positive, 1))
        predictions = {k: clf.decision_function(d) for k, (d, *_) in dev.items()}
        for weight in [0.25, 0.5, 0.75]:
            for offset in [-1.0, 0.0, 1.0]:
                cubes = {
                    p: collect(
                        margins(old, predictions[p], d, weight, offset), m, len(rows)
                    )
                    for p, (d, m, rows, old) in dev.items()
                }
                policy = {"review": tune(cubes["dev"], 35)}
                metrics = {
                    p: report(c, dev[p][2], policy)["review"] for p, c in cubes.items()
                }
                main = metrics["dev"]["all"]
                oral = metrics["spoken-dev"]["all"]
                print(
                    leaves,
                    weight,
                    offset,
                    main["hits"],
                    oral["hits"],
                    oral["flags"],
                    flush=True,
                )
                records.append(
                    {
                        "leaves": leaves,
                        "steps": steps,
                        "positive_weight": positive,
                        "weight": weight,
                        "aux_offset": offset,
                        "policy": policy,
                        "metrics": metrics,
                    }
                )
                rank = (
                    oral["flags"] <= 10,
                    main["hits"] + oral["hits"],
                    main["strict"] + oral["strict"],
                    -abs(offset),
                )
                if best is None or rank > best:
                    best = rank
                    winner = export(clf)
                    chosen = len(records) - 1
                    winner.update(weight=weight, aux_offset=offset, policy=policy)
    for p, (d, m, rows, old) in dev.items():
        s = margins(old, predict(winner, d), d, winner["weight"], winner["aux_offset"])
        assert (
            report(collect(s, m, len(rows)), rows, winner["policy"])["review"]
            == records[chosen]["metrics"][p]
        )
    print("selected", chosen, flush=True)
    (here / "development.json").write_text(
        json.dumps(
            {"sampling": sampling, "selected": chosen, "settings": records}, indent=2
        )
        + "\n"
    )
    (here / "model.json").write_text(json.dumps(winner, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    train()
