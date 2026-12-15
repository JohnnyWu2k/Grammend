"""Contrast an observed token with each plausible replacement in the same BERT context."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from evaluate import apply
from fiction.fuse import cues, masked
from fit import W, b, choices, ids, lex, role
from gate import word_info
from scan import targets, texts
from specialists.rank import forms, probabilities, support, tags

folder = Path("paired")


@lru_cache(100000)
def attributes(w, v):
    return [
        *word_info(w, v),
        int(w.startswith(v) or v.startswith(w)),
        int(w.endswith(v) or v.endswith(w)),
        int(v.rstrip("s") in lex),
        int(w[0] in "aeiou"),
        int(v[0] in "aeiou"),
        role(w),
        role(v),
    ]


def columns(w, key, x, top, norm):
    opts = choices(w)
    if not opts:
        return
    i = key.index(103)
    score = masked(x)
    p = probabilities(x)

    def raw(v):
        k = ids(v)
        return float(W[k] @ x + b[k]) if k != 100 else -12.0

    def syntax(v):
        return float(np.log(max(support(v, p), 1e-7))) if v in forms else -15.0

    candidates = [v for v in opts if v != w]
    if not candidates:
        return
    s = {v: score(v) for v in [w, *candidates]}
    r = {v: raw(v) for v in s}
    u = {v: syntax(v) for v in s}
    group = 0 if w not in lex and w not in forms else 1 if w in forms else 2
    context = [
        len(candidates),
        float(top - norm),
        *p.tolist(),
        *[int(key[i - 1] in c) for c in cues],
        *[int(key[i + 1] in c) for c in cues],
    ]
    for v in candidates:
        vals = [group, *context, *attributes(w, v)]
        for a in [r, s, u]:
            vals.extend(
                [
                    a[w],
                    a[v],
                    a[v] - a[w],
                    a[v] - max((a[k] for k in candidates if k != v), default=-20),
                    a[w] - max(a[k] for k in candidates),
                ]
            )
        vals.extend(
            [
                r[v] - top,
                r[w] - top,
                r[v] - norm,
                r[w] - norm,
                int(ids(w) in key),
                int(ids(v) in key),
            ]
        )
        for word in [w, v]:
            vals.extend(int(t in tags.get(word, [])) for t in range(5))
        yield v, vals


def dataset(rows, lookup, excluded):
    entries = {}
    work = []
    for n, (original, corrupt) in enumerate(texts(rows)):
        for side, text in enumerate((original, corrupt)):
            for pos, w, key in targets(text):
                if key in excluded:
                    continue
                if key not in entries:
                    entries[key] = len(entries)
                work.append((n, side, text, original, pos, w, key))
    keys = list(entries)
    stats = []
    for start in range(0, len(keys), 256):
        x = np.stack([lookup[k] for k in keys[start : start + 256]])
        logits = x @ W.T + b
        stats.extend(zip(logits.max(1), logsumexp(logits, axis=1)))
    matrix = []
    meta = []
    for j, (n, side, text, original, pos, w, key) in enumerate(work):
        for v, f in columns(w, key, lookup[key], *stats[entries[key]]):
            correct = side and apply(text, (pos, w, v, 0)) == original
            meta.append((j, n, side, int(correct), f[0]))
            matrix.append(f)
    return np.asarray(matrix, "f"), np.asarray(meta, np.int32)
