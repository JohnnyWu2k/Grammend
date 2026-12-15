"""Pool time cues independently of absolute word position."""

import numpy as np

from .grammar import vocab

classes = [
    "yesterday ago previously earlier formerly",
    "tomorrow next upcoming soon later",
    "now currently presently moment today",
    "last previous prior",
    "always usually every each often regularly normally sometimes daily weekly",
    "already ever never yet once twice times far recently",
    "before after until",
    "since",
    "for",
    "by",
    "when while during as",
    "seconds minutes hours days weeks months years decades ages",
    "second minute hour day week month year decade",
    "this that",
    "all entire throughout",
    "sunday monday tuesday wednesday thursday friday saturday",
    "morning afternoon evening night noon midnight dawn breakfast lunch dinner",
    "january february march april may june july august september october november december",
    "then",
    "time",
    "was were had did",
    "has have is are am",
    "will",
    "just still right",
]
lookup = np.zeros((30522, len(classes)), "f")
for j, group in enumerate(classes):
    for w in group.split():
        if w in vocab:
            lookup[vocab[w], j] = 1


def pool(words):
    return lookup[words[:, :12]].sum(axis=1).clip(0, 1) * 4
