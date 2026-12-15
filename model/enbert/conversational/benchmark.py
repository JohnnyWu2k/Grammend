"""Compare the frozen candidate against unseen scans, including spoken controls."""

import hashlib
import json
import sys

import numpy as np
from scipy.special import logsumexp

from fiction.suggest import encoder
from fit import W, b
from paired.benchmark import qualifies
from paired.features import columns, folder
from paired.train import collect, read, report
from scan import targets
from spoken.benchmark import controls

from .features import enriched, extra, here
from .train import margins, predict, prior_models, prior_scores, spoken


def score(x, models):
    base, voice, model = models
    old = prior_scores(x, base, voice)
    return margins(old, predict(model, x), x, model["weight"], model["aux_offset"])


def suggest(text, run, models):
    policy = models[-1]["policy"]["review"]
    for i, w, key in targets(text):
        h = run(key)
        logits = W @ h + b
        pairs = [
            (v, f + extra(w, v, key))
            for v, f in columns(w, key, h, logits.max(), logsumexp(logits))
        ]
        if not pairs:
            continue
        scores = score(np.asarray([f for _, f in pairs], "f"), models)
        j = int(scores.argmax())
        if scores[j] >= policy[pairs[j][1][0]]:
            yield i, w, pairs[j][0]


def benchmark(models):
    model = models[-1]
    dev = json.loads((here / "development.json").read_text())
    settings = dev["settings"][dev["selected"]]
    assert all(model[k] == settings[k] for k in ["weight", "aux_offset", "policy"])
    result = {
        "policy": model["policy"],
        "digests": {
            p.name: hashlib.sha256((p / "model.json").read_bytes()).hexdigest()
            for p in [folder, spoken, here]
        },
    }
    for part, n in [
        ("dev", 1224),
        ("spoken-dev", 350),
        ("test", 1149),
        ("external", 520),
        ("spoken-test", 500),
    ]:
        x, m = enriched(part)
        rows = read(part)
        assert len(rows) == n
        s = score(x, models)
        stats = report(collect(s, m, n), rows, model["policy"])["review"]
        if part in settings["metrics"]:
            assert stats == settings["metrics"][part]
        result[part] = stats
        print(part, stats["all"], flush=True)
    run = encoder()
    flags = [i for i, s in enumerate(controls) if list(suggest(s, run, models))]
    result["colloquial"] = {"n": len(controls), "flagged": flags}
    result["qualified"] = qualifies(result["test"]["all"])
    (here / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["qualified"], flags)


if __name__ == "__main__":
    models = (*prior_models(), json.loads((here / "model.json").read_text()))
    if len(sys.argv) == 1:
        benchmark(models)
    else:
        run = encoder()
        for text in sys.argv[1:]:
            print(text, list(suggest(text, run, models)))
