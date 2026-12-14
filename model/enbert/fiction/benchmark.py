"""Compare thresholds on dev only. Each row is a sentence, never a supplied error position."""

import json
import sys

import numpy as np

from evaluate import apply, cache, gate, summary
from fit import data
from gate import candidate, confidence
from scan import targets, texts

from .corpus import books, groups, here
from .fuse import A, masked, pick
from .model import load, score


def collect(part, lookup, name):
    params = load() if name == "combined" else None
    model = json.loads((here / (name + ".json")).read_text())
    rows, _ = data(part)
    results = np.full((len(rows), 3, 2), -100.0)
    # columns for non-verb and verb proposals. Values are max scores on
    # original, correct first suggestion on corrupted, extra suggestions.
    for n, (s, wrong) in enumerate(texts(rows)):
        for t in [s, wrong]:
            for i, w, key in targets(t):
                x = lookup[key]
                isverb = int(w in groups)
                if isverb:
                    v, g = pick(w, key, masked(x), params, model)
                else:
                    c = candidate(w, x, A)
                    if not c:
                        continue
                    v, f = c
                    g = confidence(f, gate)
                idx = 0 if t == s else 1 if apply(t, (i, w, v, g)) == s else 2
                results[n, idx, isverb] = max(results[n, idx, isverb], g)
    return results, [r["kind"] for r in rows]


def tune(scores, budget):
    from pathlib import Path

    # In review mode match the previous development-set flag budget.
    previous = json.loads(Path("dev.json").read_text())["trained"]["review"]["all"]
    assert previous["pairs"] == len(scores)
    ceiling = previous["flags"] if budget is None else len(scores) * budget
    best = (-1, -1, -9999)
    for a in [0.5] if budget is None else np.arange(0, 7, 0.25):
        flags, hits, extra = (scores[:, :, 0] >= a).T
        for b in np.arange(-5, 9, 0.125):
            fp, y, e = (scores[:, :, 1] >= b).T
            cost = int(np.sum(flags | fp))
            if cost > ceiling:
                continue
            recovered = y | hits
            strict = recovered & ~(extra | e)
            rank = (int(recovered.sum()), int(strict.sum()), -cost)
            if rank > best:
                best = rank
                thresholds = [float(a), float(b)]
    return thresholds


def metrics(scores, kinds, thresholds):
    decisions = np.max(scores - np.asarray(thresholds), axis=2)
    return summary([(k, *r) for k, r in zip(kinds, decisions.tolist())], 0)


if __name__ == "__main__":
    part = sys.argv[1]
    lookup = cache(part)
    report = {}
    for name in ["control", "combined"]:
        scores, kinds = collect(part, lookup, name)
        if part == "dev":
            policy = {
                "review": tune(scores, None),
                "strict_budget": tune(scores, 0.029),
            }
        else:
            policy = json.loads((here / "dev.json").read_text())[name]["policy"]
        report[name] = {"policy": policy}
        for mode, thresholds in policy.items():
            results = metrics(scores, kinds, thresholds)
            report[name][mode] = results
            print(name, mode, thresholds, results["all"], results["verb"], flush=True)
    split = "development" if part == "dev" else "holdout"
    report["fiction_only"] = score(np.load(books / (split + ".npy")), load())
    (here / (part + ".json")).write_text(json.dumps(report, indent=2) + "\n")
