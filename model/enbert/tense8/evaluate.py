"""Fixed-weight transfer to the previous benchmarks. Never calibrate on PUD."""

import json
from functools import lru_cache

import numpy as np

from fiction.benchmark import metrics, tune
from fit import data
from specialists.bench import datasets, score
from specialists.rank import choose, forms, here, opposite, tags
from specialists.tense import design

from .grammar import folder, vocab
from .model import forward, restore


@lru_cache
def params():
    return restore()


@lru_cache(maxsize=40000)
def evidence(w, key):
    i = key.index(103)
    base = "be" if w in opposite else forms[w][0]
    ids = (
        ([0] * 6 + list(key[1:i]))[-6:]
        + (list(key[i + 1 : -1]) + [0] * 6)[:6]
        + [vocab.get(base, 100)]
    )
    p = forward(params(), np.array([ids]))[2][0]
    return float(np.log((p[4] + 1e-6) / (p[0] + 1e-6)))


def tense(w):
    if w in opposite:
        return int(w in ["was", "were"])
    t = tags[w]
    if 2 in t:
        return None if 0 in t else 1
    if 0 in t or 1 in t:
        return 0
    return None


def adjusted(w, key, x, m, signal=evidence):
    v, g = choose(w, key, x, m)
    a, b = tense(w), tense(v)
    if a is not None and b is not None and a != b:
        g += 0.15 * (b - a) * float(np.clip(signal(w, key), -4, 4))
    return v, g


def run(signal=evidence, destination=folder):
    def chooser(w, key, x, m):
        return adjusted(w, key, x, m, signal)

    rows, lookup = datasets("dev")
    scores = score(rows, lookup, ["specialists"], chooser)["specialists"]
    policy = {"review": tune(scores, None), "strict_budget": tune(scores, 0.029)}
    result = {"policy": policy}
    for part in ["dev", "test", "external"]:
        if part != "dev":
            rows, lookup = datasets(part)
            scores = score(rows, lookup, ["specialists"], chooser)["specialists"]
        result[part] = {
            k: metrics(scores, [r["kind"] for r in rows], t) for k, t in policy.items()
        }
        print(part, result[part]["review"]["all"], flush=True)
    rows, h = data("tense")
    x, y = design(rows, h)
    m = json.loads((here / "blend.json").read_text())["specialists"]
    prior = x @ m["weights"] + m["bias"]
    small = np.array([signal(r["word"], tuple(r["ids"])) for r in rows])
    result["pud"] = {"size": len(y)}
    for name, s in [
        ("small", small),
        ("prior", prior),
        ("combined", prior + 0.15 * small.clip(-4, 4)),
    ]:
        hit = (s > 0) == y
        result["pud"][name] = {
            "hits": int(hit.sum()),
            "past": int(hit[y == 1].sum()),
            "present": int(hit[y == 0].sum()),
        }
    print(result["pud"])
    (destination / "transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
