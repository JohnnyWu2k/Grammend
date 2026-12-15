"""Factorized time, aspect and missing auxiliary models on the frozen compact encoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from tense8.grammar import folder
from tense8.model import forward, load, restore

out = Path("factors")
encoder = restore()
# Remove the leading auxiliary; keep the rest and the main verb form.
# Group finite BE and HAVE by tense, leaving person agreement to the existing specialist.
families = ["none", "present BE", "past BE", "present HAVE", "past HAVE", "will"]
prefix = np.array([0, 1, 3, 3, 0, 2, 4, 4, 5, 5, 5, 5])
tails = [
    "finite",
    "V-ing",
    "V-en",
    "been V-ing",
    "base",
    "be V-ing",
    "have V-en",
    "have been V-ing",
]
tail = np.array([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7])


def features(words):
    x, h, _ = forward(encoder, words)
    return np.column_stack((np.ones(len(words), "f"), h * 0.25, x * 0.2))


def with_tail(x, t):
    return np.column_stack((x, 4 * np.eye(len(tails), dtype="f")[t]))


def fit():
    info = json.loads((folder / "sampling.json").read_text())
    d = np.concatenate([load(s) for s in info["train"]])
    assert len(d) == 8000000 and hashlib.sha256(d).hexdigest() == info["sha256"]
    valid = np.concatenate([load(s + "_validation") for s in ["wiki", "books"]])
    dim = features(d["x"][:1]).shape[1]
    heads = [np.zeros(shape, "f") for shape in [(dim, 3), (dim, 4), (dim + 8, 6)]]
    m, v = [[a.copy() for a in heads] for _ in range(2)]
    best = [float("inf")] * 3
    chosen = [None] * 3
    epochs = [0] * 3
    log = []
    rng = np.random.default_rng(312)
    step = 0
    for epoch, lr in enumerate([0.008, 0.003, 0.001], 1):
        order = rng.permutation(len(d))
        for start in range(0, len(d), 8192):
            rows = d[order[start : start + 8192]]
            step += 1
            x = features(rows["x"])
            y = rows["y"]
            for k, (z, target) in enumerate(
                [(x, y // 4), (x, y % 4), (with_tail(x, tail[y]), prefix[y])]
            ):
                g = softmax(z @ heads[k], axis=1)
                g[np.arange(len(g)), target] -= 1
                grad = z.T @ g / len(g)
                m[k] = 0.9 * m[k] + 0.1 * grad
                v[k] = 0.999 * v[k] + 0.001 * grad**2
                heads[k] -= (
                    lr
                    * np.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                    * m[k]
                    / (np.sqrt(v[k]) + 1e-8)
                )
        x = features(valid["x"])
        y = valid["y"]
        losses = []
        for k, (z, target) in enumerate(
            [(x, y // 4), (x, y % 4), (with_tail(x, tail[y]), prefix[y])]
        ):
            p = softmax(z @ heads[k], axis=1)
            loss = float(-np.log(p[np.arange(len(y)), target].clip(1e-9)).mean())
            losses.append(loss)
            if loss < best[k]:
                best[k] = loss
                chosen[k] = heads[k].copy()
                epochs[k] = epoch
        print(epoch, losses, flush=True)
        log.append(losses)
        np.savez(out / "heads.npz", time=chosen[0], aspect=chosen[1], aux=chosen[2])
        (out / "training.json").write_text(
            json.dumps(
                {
                    "samples": len(d),
                    "digest": info["sha256"],
                    "validation_losses": log,
                    "epochs": epochs,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    fit()
