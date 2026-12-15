"""Inspect masked verb-phrase scores. No automatic changes."""

import sys

import numpy as np

from .grammar import names, render, spans, tokens, vector
from .model import forward, restore


def rank(text, params):
    words = tokens(text)
    for a, b, base, y in spans(words):
        source = " ".join(words[a:b])
        prev = words[a - 1] if a else ""
        person = (
            "first"
            if prev == "i"
            else "plural"
            if prev in ["we", "you", "they"]
            else "third"
        )
        if render(base, y, person) != source:
            person = next(
                (
                    p
                    for p in ["third", "plural", "first"]
                    if render(base, y, p) == source
                ),
                person,
            )
        ids = np.array([vector(words[:a], words[b:], base)])
        prob = forward(params, ids)[2][0]
        choices = [
            (names[k], render(base, int(k), person), float(prob[k]))
            for k in np.argsort(-prob)
            if base != "be" or k % 4 not in (1, 3)
        ]
        yield source, names[y], choices[:3]


if __name__ == "__main__":
    for source, label, top in rank(" ".join(sys.argv[1:]), restore()):
        print(source, label, top)
