"""Blind scans with the same rule-free protocol and budgets as the fiction experiment."""

import json
import sys

import numpy as np

from evaluate import apply, cache, gate
from fiction.benchmark import metrics, tune
from fiction.fuse import A, masked, pick
from fiction.model import load
from fit import data
from gate import candidate, confidence
from scan import targets, texts

from .examples import here, loadset
from .rank import choose, forms


def datasets(part):
    if part == "external":
        rows, X = data("externalmasks")
        return loadset(part), {tuple(r["ids"]): x for r, x in zip(rows, X)}
    return loadset(part), cache(part)


def score(rows, lookup, names, chooser=choose):
    heads = {
        name: json.loads((here / (name + ".json")).read_text())
        for name in names
        if name != "fiction"
    }
    results = {name: np.full((len(rows), 3, 2), -100.0) for name in names}
    if "fiction" in names:
        params = load()
        model = json.loads(open_file("fiction/combined.json"))
    for n, (s, wrong) in enumerate(texts(rows)):
        for t in [s, wrong]:
            for i, w, key in targets(t):
                x = lookup[key]
                if w in forms:
                    proposals = {
                        name: chooser(w, key, x, m) for name, m in heads.items()
                    }
                    if "fiction" in names:
                        proposals["fiction"] = pick(w, key, masked(x), params, model)
                else:
                    c = candidate(w, x, A)
                    if not c:
                        continue
                    v, f = c
                    proposals = dict.fromkeys(names, (v, confidence(f, gate)))
                for name, (v, g) in proposals.items():
                    idx = 0 if t == s else 1 if apply(t, (i, w, v, g)) == s else 2
                    col = int(w in forms)
                    results[name][n, idx, col] = max(results[name][n, idx, col], g)
    return results


def open_file(filename):
    from pathlib import Path

    return Path(filename).read_text()


def run(part):
    rows, lookup = datasets(part)
    report = {}
    names = ["control", "specialists"]
    if part == "external":
        names.append("fiction")
    for name, scores in score(rows, lookup, names).items():
        if part == "dev":
            policy = {
                "review": tune(scores, None),
                "strict_budget": tune(scores, 0.029),
            }
        elif name == "fiction":
            policy = json.loads(open_file("fiction/dev.json"))["combined"]["policy"]
        else:
            policy = json.loads((here / "dev.json").read_text())[name]["policy"]
        report[name] = {"policy": policy}
        for mode, thresholds in policy.items():
            stats = metrics(scores, [r["kind"] for r in rows], thresholds)
            report[name][mode] = stats
            print(
                part,
                name,
                mode,
                thresholds,
                stats["all"],
                stats.get("verb"),
                flush=True,
            )
        if part == "external":
            report[name]["genres"] = metrics(
                scores, [r["genre"] for r in rows], policy["review"]
            )
    (here / (part + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
