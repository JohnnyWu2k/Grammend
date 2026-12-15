"""Apply the frozen mixture without using an answer key or target position."""

import json
import sys

from scipy.special import logsumexp

from fiction.suggest import encoder
from fit import W, b
from gate import confidence
from paired.features import columns
from scan import targets

from .corpus import here
from .train import ranker


def suggest(text, run, model, base):
    mix = model["mix"]
    for i, w, key in targets(text):
        x = run(key)
        logits = W @ x + b
        choices = [
            ((1 - mix) * confidence(f, base) + mix * confidence(f, model), v, f[0])
            for v, f in columns(w, key, x, logits.max(), logsumexp(logits))
        ]
        if choices:
            score, v, group = max(choices, key=lambda z: z[0])
            if score >= model["policy"]["review"][group]:
                yield i, w, v


if __name__ == "__main__":
    run = encoder()
    model = json.loads((here / "model.json").read_text())
    base = ranker()
    for text in sys.argv[1:]:
        print(text, list(suggest(text, run, model, base)))
