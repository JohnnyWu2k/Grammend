"""A compact contextual verb head initialized with the English BERT embedding table."""

import json

import numpy as np

from .corpus import books, context, groups, here, token


def forward(rows, params):
    E, W, b, U, c = params
    X = E[rows[:, :9]].reshape(len(rows), -1)
    X = np.column_stack((X, np.eye(6, dtype="f")[rows[:, 9]] * 3))
    H = np.maximum(0, X @ W + b)
    S = H @ U + c
    S[np.arange(5)[None, :] >= rows[:, 9, None]] = -1e4
    return X, H, S


def score(rows, params):
    S = forward(rows, params)[-1]
    y = rows[:, 10]
    best = S.max(1)
    return {
        "total": len(rows),
        "hits": int((S.argmax(1) == y).sum()),
        "loss": float(
            np.mean(
                best
                + np.log(np.exp(S - best[:, None]).sum(1))
                - S[np.arange(len(y)), y]
            )
        ),
    }


def init():
    from fit import W

    # Use leading principal components, then train the input table and head jointly.
    centered = W - W.mean(0)
    _, V = np.linalg.eigh(centered.T @ centered)
    E = centered @ V[:, -24:]
    E /= np.maximum(E.std(0), 1e-6)
    E[0] = 0
    rng = np.random.default_rng(177)
    return [
        E.astype("f"),
        rng.normal(0, 0.085, (222, 80)).astype("f"),
        np.zeros(80, "f"),
        rng.normal(0, 0.08, (80, 5)).astype("f"),
        np.zeros(5, "f"),
    ]


def fit(rows, dev, name, epochs):
    print(name, len(rows), len(dev), flush=True)
    rng = np.random.default_rng(273)
    params = init()
    E, W, _b, U, _c = params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best = float("inf")
    logs = []
    for epoch in range(epochs):
        rng.shuffle(rows)
        for i in range(0, len(rows), 2048):
            r = rows[i : i + 2048]
            X, H, S = forward(r, params)
            P = np.exp(S - S.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(r)), r[:, 10]] -= 1
            P /= len(r)
            dH = (P @ U.T) * (H > 0)
            dX = (dH @ W.T)[:, :216].reshape(-1, 24)
            # Accumulate gradients only for word ids occurring in this batch.
            keys, inv = np.unique(r[:, :9].flatten(), return_inverse=True)
            dE = np.zeros((len(keys), 24), "f")
            np.add.at(dE, inv, dX)
            gradients = [dE, X.T @ dH, dH.sum(0), H.T @ P, P.sum(0)]
            for k, (g, p) in enumerate(zip(gradients, params)):
                sl = keys if k == 0 else slice(None)
                m[k][sl] = 0.9 * m[k][sl] + 0.1 * g
                v[k][sl] = 0.999 * v[k][sl] + 0.001 * g * g
                p[sl] -= (
                    (0.003 if k else 0.008)
                    * (0.75**epoch)
                    * m[k][sl]
                    / (np.sqrt(v[k][sl]) + 1e-7)
                )
            E[0] = 0
        metrics = score(dev, params)
        print(epoch + 1, metrics, flush=True)
        logs.append(metrics)
        if metrics["loss"] < best:
            best = metrics["loss"]
            np.savez_compressed(
                here / (name + ".npz"), *[p.astype("float16") for p in params]
            )
        elif epoch >= 2:
            break
    (here / (name + "-training.json")).write_text(json.dumps(logs, indent=2) + "\n")


def load(name="context"):
    with np.load(here / (name + ".npz")) as m:
        return [a.astype("f") for a in m.values()]


def prior(w, key, params):
    forms = groups.get(w)
    if not forms:
        return {}
    r = np.asarray([[*context(key), token(forms[0]), len(forms)]])
    logits = forward(r, params)[-1][0, : len(forms)]
    return dict(zip(forms, (logits - logits.mean()).tolist()))


if __name__ == "__main__":
    fit(np.load(books / "train.npy"), np.load(books / "development.npy"), "context", 6)
