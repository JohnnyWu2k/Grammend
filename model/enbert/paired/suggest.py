"""Inspect a sentence with exactly the paired model's proposal and threshold rules."""

import json
import sys

from scipy.special import logsumexp

from fiction.suggest import encoder
from fit import W, b
from gate import confidence
from scan import targets

from .features import columns, folder


def suggest(text, run, model, mode="review"):
    for i, w, key in targets(text):
        x = run(key)
        logits = W @ x + b
        options = [
            (confidence(f, model), v, f[0])
            for v, f in columns(w, key, x, logits.max(), logsumexp(logits))
        ]
        if not options:
            continue
        score, word, group = max(options, key=lambda item: item[0])
        if score >= model["policy"][mode][group]:
            yield i, w, word


if __name__ == "__main__":
    model = json.loads((folder / "model.json").read_text())
    run = encoder()
    for text in sys.argv[1:]:
        print(text, list(suggest(text, run, model)))
