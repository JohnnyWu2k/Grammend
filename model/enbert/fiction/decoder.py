"""Retrain the parameter-efficient BERT decoder, keeping modern gate data separate."""

import json

import numpy as np

from fit import data, pack, report, train

from .corpus import here


def run():
    rows, X = data("train")
    excluded = {
        tuple(r["ids"])
        for p in ("dev", "devscan", "test", "testscan")
        for r in data(p)[0]
    }
    keep = [i for i, r in enumerate(rows) if tuple(r["ids"]) not in excluded]
    rows = [rows[i] for i in keep]
    modern, H = data("modern")
    keep2 = [i for i, r in enumerate(modern) if i % 3 != 0 and r["verb"]]
    rows.extend(dict(modern[i], wrong=modern[i]["word"]) for i in keep2)
    X = np.concatenate((X[keep], H[keep2]))
    dev, D = data("dev")
    adapter = train(X, pack(rows, X), 3000)
    results = report(dev, D, pack(dev, D), adapter)
    print("decoder", len(keep2), results, flush=True)
    (here / "decoder.json").write_text(
        json.dumps(
            {"additional": len(keep2), "regularization": 3000, "development": results},
            indent=2,
        )
        + "\n"
    )
    np.save(here / "adapter.npy", adapter)


if __name__ == "__main__":
    run()
