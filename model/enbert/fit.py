"""Parameter-efficient supervised adaptation of the BERT MLM decoder with tied output offsets."""

import json
import re
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
from scipy.optimize import minimize
from scipy.special import log_softmax

from prepare import assets, forms, root, vocab


def weights():
    model = onnx.load(assets / "en.onnx")
    pars = {
        i.name: onnx.numpy_helper.to_array(i)
        for i in model.graph.initializer
        if "word_embeddings" in i.name or i.name == "cls.predictions.bias"
    }
    mat, offset, scale = [
        pars["bert.embeddings.word_embeddings.weight_" + k]
        for k in ("quantized", "zero_point", "scale")
    ]
    return (mat.astype("f") - offset) * scale, pars["cls.predictions.bias"]


W, b = weights()
lex = set(
    re.findall("[a-z]+", Path("../../src/data/english.generated.ts").read_text())
) | {k for k in vocab if k.isalpha()}
reverse = defaultdict(set)
for w, options in forms.items():
    for v in options:
        reverse[v].update([w, v])
bydelete = defaultdict(set)


def deletions(w):
    return {w[:i] + w[i + 1 :] for i in range(len(w))}


for w in sorted(lex):
    if len(w) >= 4 and re.fullmatch("[a-z]+", w):
        for k in deletions(w):
            bydelete[k].add(w)


@lru_cache(None)
def choices(w):
    if w in reverse or w in lex:
        return sorted({w} | reverse[w])
    pool = set(bydelete[w])
    for k in deletions(w):
        if k in lex:
            pool.add(k)
        pool.update(v for v in bydelete[k] if sum(a != b for a, b in zip(w, v)) <= 1)
    for i in range(len(w) - 1):
        v = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        if v in lex:
            pool.add(v)
    return sorted(pool)


# Share parameter updates across verbs with the same morphological role.
roles = {}
for v in json.loads(
    subprocess.check_output(
        [
            "bun",
            "-e",
            'import {ENGLISH_VERBS} from "../../src/data/english-verbs"; console.log(JSON.stringify(ENGLISH_VERBS))',
        ]
    )
):
    for word in v.values():
        roles.setdefault(word, "/".join(k for k in sorted(v) if v[k] == word))
for w in reverse:
    if w not in roles or w in [
        "is",
        "are",
        "am",
        "was",
        "were",
        "have",
        "has",
        "had",
        "do",
        "did",
        "does",
    ]:
        roles[w] = w
labels = sorted(set(roles.values()))


@lru_cache(None)
def role(w):
    return labels.index(roles[w]) if w in roles else len(labels)


@lru_cache(None)
def ids(w):
    return vocab.get(w, 100)


def data(part):
    rows = json.loads((root / (part + ".json")).read_text())
    X = np.load(root / (part + ".npy"))
    return rows, X


def pack(rows, X, field="wrong"):
    sets = [choices(r[field]) for r in rows]
    width = max(map(len, sets))
    scores = np.full((len(rows), width), -1e4)
    classes = np.full(scores.shape, len(labels), int)
    gold = np.full(len(rows), -1)
    for i, (opts, r) in enumerate(zip(sets, rows)):
        if r["word"] in opts:
            gold[i] = opts.index(r["word"])
        for j, w in enumerate(opts):
            tok = ids(w)
            scores[i, j] = W[tok] @ X[i] + b[tok] if tok != 100 else -12
            classes[i, j] = role(w)
    return sets, scores, classes, gold


def predict(X, p, A):
    _, scores, classes, _ = p
    return (
        scores
        + np.column_stack((X @ A, np.zeros(len(X))))[
            np.arange(len(X))[:, None], classes
        ]
    )


def train(X, p, reg):
    _, scores, classes, gold = p
    use = (gold >= 0) & ((scores > -1e3).sum(1) > 1)
    X = X[use].astype(float)
    scores = scores[use]
    classes = classes[use]
    gold = gold[use]
    print("contrastive examples", len(X))
    n = len(labels)
    ix = np.arange(len(X))

    def f(a):
        A = a.reshape(-1, n)
        logprob = log_softmax(predict(X, (None, scores, classes, None), A), axis=1)
        loss = -logprob[ix, gold].sum() + reg / 2 * (a @ a)
        residual = np.exp(logprob)
        residual[ix, gold] -= 1
        grad = np.zeros((len(X), n + 1))
        np.add.at(grad, (ix[:, None], classes), residual)
        return loss, (X.T @ grad[:, :n]).ravel() + reg * a

    result = minimize(
        f, np.zeros(768 * n), jac=True, method="L-BFGS-B", options={"maxiter": 60}
    )
    return result.x.reshape(768, n).astype("f")


def report(rows, X, p, A, margin=0):
    sets, _, _, gold = p
    scores = predict(X, p, A)
    stats = defaultdict(Counter)
    for i, (r, opts) in enumerate(zip(rows, sets)):
        word = r["wrong"]
        if word in opts:
            scores[i, opts.index(word)] += margin
        for k in [r["kind"], "all"]:
            c = stats[k]
            c["n"] += 1
            c["coverage"] += int(gold[i] >= 0)
            c["hit"] += int(scores[i].argmax() == gold[i])
    return {k: dict(v) for k, v in stats.items()}


if __name__ == "__main__":
    rows, X = data("train")
    held = {tuple(r["ids"]) for split in ["dev", "test"] for r in data(split)[0]}
    keep = [i for i, r in enumerate(rows) if tuple(r["ids"]) not in held]
    rows = [rows[i] for i in keep]
    X = X[keep]
    p = pack(rows, X)
    dev, D = data("dev")
    q = pack(dev, D)
    best = -1
    for reg in [0, 3000, 1000, 300, 100, 30, 10]:
        A = train(X, p, reg) if reg else np.zeros((768, len(labels)), dtype="f")
        result = report(dev, D, q, A)
        print(reg, result, flush=True)
        if result["all"]["hit"] > best:
            best = result["all"]["hit"]
            np.save("adapter.npy", A)
            Path("decoder.json").write_text(
                json.dumps({"l2": reg, "roles": labels, "dev": result}, indent=2) + "\n"
            )
