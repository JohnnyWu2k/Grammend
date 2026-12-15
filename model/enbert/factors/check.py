import json

import numpy as np

from tense8.grammar import folder
from tense8.model import load

from .context import features as surrounding
from .heads import features, out, prefix, tail
from .report import aux, evaluate, joint
from .suggest import inspect


def check():
    info = json.loads((out / "training.json").read_text())
    assert (
        info["samples"] == 8000000
        and info["digest"]
        == json.loads((folder / "sampling.json").read_text())["sha256"]
    )
    assert (np.argmin(info["validation_losses"], axis=0) + 1).tolist() == info["epochs"]
    assert len(set(zip(tail, prefix))) == 11
    assert all(tail[y] == tail[y + 4] and prefix[y] != prefix[y + 4] for y in (1, 2, 3))
    assert aux.shape[1] == 6 and not any(surrounding([], []))
    d = load("challenge")
    assert np.isfinite(joint(features(d["x"]))).all()
    assert evaluate(d) == json.loads((out / "results.json").read_text())["challenge"]

    def target(text):
        return next(r for r in inspect(text) if "first_auxiliary" in r)

    a = target("They have been working.")
    b = target("They had been working.")
    assert (
        a["masked_top3"] == b["masked_top3"]
        and a["first_auxiliary"] == b["first_auxiliary"]
    )
    assert a["context_log_odds"] == 0
    assert (
        target("It was yesterday. They have been working.")["context_log_odds"]
        > target("It happens every day. They have been working.")["context_log_odds"]
    )
    assert target("They had been working. It was yesterday.")["context_log_odds"] != 0
    print(
        "Verified data digest, epoch selection, held-out scores, masking and adjacent sentences."
    )


if __name__ == "__main__":
    check()
