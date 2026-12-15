"""Small trainable tense classifier, initialized with compressed BERT embeddings."""

import argparse
import gzip
import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix

from .cues import classes, pool
from .grammar import cache, folder


def load(split):
    with gzip.open(cache / (split + ".gz")) as f:
        return np.frombuffer(f.read(), dtype=[("x", "<u2", 13), ("y", "u1")])


def forward(params, words):
    E, W, b, V, c = params
    x = E[words].reshape(len(words), -1)
    if W.shape[0] > 156:
        x = np.column_stack((x, pool(words)))
    h = np.maximum(x @ W + b, 0)
    z = h @ V + c
    p = np.exp(z - z.max(1, keepdims=True))
    return x, h, p / p.sum(1, keepdims=True)


def restore():
    with np.load(folder / "compact.npz") as d:
        return [d[k] for k in d.files]


def measure(params, d):
    y = d["y"]
    p = forward(params, d["x"])[2]
    matrix = np.bincount(y * 12 + p.argmax(1), minlength=144).reshape(12, 12)
    return {
        "n": len(d),
        "accuracy": float(matrix.trace() / len(d)),
        "loss": float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
        "support": matrix.sum(1).tolist(),
        "correct": matrix.diagonal().tolist(),
    }


def train(baseline=False):
    from fit import W as bert

    info = json.loads((folder / "sampling.json").read_text())
    d = np.concatenate([load(s) for s in info["train"]])
    assert len(d) == 8000000 and hashlib.sha256(d).hexdigest() == info["sha256"]
    words = d["x"].copy()
    labels = d["y"].copy()
    rng = np.random.default_rng(38)
    centered = bert - bert.mean(0)
    E = centered @ np.linalg.eigh(centered.T @ centered)[1][:, -12:]
    E /= E.std(0)
    E[0] = 0
    params = [
        E,
        rng.normal(0, 0.09, (156 if baseline else 156 + len(classes), 64)).astype("f"),
        np.zeros(64, "f"),
        rng.normal(0, 0.1, (64, 12)).astype("f"),
        np.zeros(12, "f"),
    ]
    m, v = [[np.zeros_like(a) for a in params] for _ in range(2)]
    dev = {s: load(s + "_validation") for s in ["wiki", "books"]}
    best = 100
    step = 0
    log = []
    for epoch, lr in enumerate([0.006, 0.003, 0.0015], 1):
        order = rng.permutation(len(d))
        for i in range(0, len(d), 4096):
            step += 1
            idx = order[i : i + 4096]
            ids = words[idx]
            # Corrupt template tokens to discourage position shortcuts.
            if not baseline:
                mask = (rng.random(ids.shape, dtype=np.float32) < 0.30) & (
                    idx[:, None] >= len(d) - info["sources"]["synthetic"]["total"]
                )
                ids[mask] = 0
            x, h, g = forward(params, ids)
            g[np.arange(len(idx)), labels[idx]] -= 1
            g /= len(idx)
            dh = (g @ params[3].T) * (h > 0)
            flat = ids.ravel().astype(np.int32)
            scatter = csr_matrix(
                (
                    np.ones(flat.size, "f"),
                    flat,
                    np.arange(flat.size + 1, dtype=np.int32),
                ),
                shape=(flat.size, len(E)),
            ).T
            de = scatter @ (dh @ params[1][:156].T).reshape(-1, 12)
            grads = [de, x.T @ dh, dh.sum(0), h.T @ g, g.sum(0)]
            for a, r, s, t in zip(params, m, v, grads):
                r *= 0.9
                r += 0.1 * t
                s *= 0.999
                s += 0.001 * t * t
                a -= (
                    lr
                    * np.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                    * r
                    / (np.sqrt(s) + 1e-8)
                )
            E[0] = 0
            if step % 500 == 0:
                print(epoch, i, flush=True)
        scores = {k: measure(params, x) for k, x in dev.items()}
        loss = sum(a["loss"] for a in scores.values())
        print(epoch, loss, flush=True)
        log.append(scores)
        if loss >= best:
            break
        best = loss
        chosen = epoch
        np.savez_compressed(folder / "compact.npz", *params)
    params = restore()
    results = {
        "parameters": sum(a.size for a in params),
        "epoch": chosen,
        "dev": log,
        "test": {
            s: measure(params, load(s))
            for s in ["wiki_test", "books_test", "challenge"]
        },
    }
    (folder / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    train(parser.parse_args().baseline)
