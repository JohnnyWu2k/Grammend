"""Inspect full-mask scores and first-auxiliary recovery as separate tasks."""

import argparse
import json
import re

import numpy as np
from scipy.special import expit, softmax

from tense8.grammar import names, spans, tokens, vector

from .calibrate import margin
from .context import features as surrounding
from .heads import families, features, out, tail
from .report import bias, joint, weights


def inspect(text, calibrated=False):
    sentences = [tokens(s) for s in re.split(r"(?<=[.!?])\s+", text.strip())]
    calibration = (
        json.loads((out / "auxiliary.json").read_text())
        if calibrated
        else {"scale": 1, "bias": 0}
    )
    for i, s in enumerate(sentences):
        ctx = surrounding(
            sentences[i - 1] if i else [],
            sentences[i + 1] if i + 1 < len(sentences) else [],
        )
        delta = float(ctx @ weights + bias) if any(ctx) else 0.0
        for a, b, base, y in spans(s):
            x = features(np.array([vector(s[:a], s[b:], base)]))
            p = softmax(joint(x, delta)[0])
            item = {
                "phrase": " ".join(s[a:b]),
                "observed": names[y],
                "context_log_odds": delta,
                "masked_top3": {
                    names[k]: round(float(p[k]), 4) for k in np.argsort(-p)[:3]
                },
            }
            if tail[y] in (1, 2, 3):
                first = 1 if tail[y] == 1 else 3
                score = float(margin(x, np.array([tail[y]]))[0])
                past = expit(score * calibration["scale"] + calibration["bias"] + delta)
                item["first_auxiliary"] = {
                    families[first]: round(float(1 - past), 4),
                    families[first + 1]: round(float(past), 4),
                }
            yield item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--ewt", action="store_true")
    args = parser.parse_args()
    print(json.dumps(list(inspect(args.text, args.ewt)), indent=2))
