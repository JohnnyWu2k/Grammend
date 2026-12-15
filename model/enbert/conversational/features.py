"""Additional observations for a token and a candidate, shared by training and inference."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from fit import choices, ids, role
from paired.train import load, read
from scan import targets, texts
from specialists.rank import tags

here = Path("conversational")


def bucket(words):
    return frozenset(ids(w) for w in words.split()) - {100}


plural = bucket("we they you these those both people children men women")
singular = bucket(
    "she he it this that everyone nobody everybody somebody someone anyone"
)
first = bucket("i")
modals = bucket("will would might must shall should could can may do does did to")
perfect = bucket("has had have")
copula = bucket("am is are was were be been being")
adverbs = bucket(
    "not never always just already really often also sometimes still usually actually probably only recently"
)
stop = bucket(". , ? ! ; and but or because if when while")
past = bucket("yesterday earlier previously ago last was were had did")
present = bucket("currently today usually now are is am does has")
aux = {"am", "is", "are", "was", "were", "do", "does", "did", "have", "has", "had"}
third = {"is", "has", "does"}
multi = {"are", "were"}
irregular = {"was", "were", "had", "did"}


@lru_cache(maxsize=100000)
def lexical(w, v):
    i = 0
    while i < min(len(w), len(v)) and w[i] == v[i]:
        i += 1
    j = 0
    while j < min(len(w), len(v)) - i and w[-1 - j] == v[-1 - j]:
        j += 1
    a = w[i : len(w) - j]
    b = v[i : len(v) - j]
    return [
        len(a),
        len(b),
        i,
        j,
        int(a == b[::-1]),
        int(i > 0 and w[i - 1] in a + b),
        int(j > 0 and w[-j] in a + b),
        int(w in aux),
        int(v in aux),
    ]


def hints(w, prev, subj):
    t = tags.get(w, [])
    bare = 0 in t
    s3 = w in third or 1 in t
    vpast = w in irregular or 2 in t
    return [
        int(s3),
        int(vpast),
        int(w in multi),
        int(w == "am"),
        int(prev in modals and bare),
        int(prev in perfect and 3 in t),
        int(prev in copula and (3 in t or 4 in t)),
        int(subj in plural and (s3 or w in ("am", "was"))),
        int(subj in singular and (w in multi or w == "am" or (bare and not vpast))),
        int(subj in first and (s3 or w in multi)),
        int(subj in first and w == "am"),
        int(subj in singular and s3),
        int(subj in plural and (w in multi or bare)),
    ]


def extra(w, v, key):
    i = key.index(103)
    left = key[1:i]
    right = key[i + 1 : -1]
    prev = next((k for k in reversed(left) if k not in adverbs), 0)
    clause = []
    for k in reversed(left[-5:]):
        if k in stop:
            break
        clause.append(k)
    subj = next((k for k in clause if k in plural or k in singular or k in first), 0)
    return [
        *lexical(w, v),
        int(prev in modals),
        int(prev in perfect),
        int(prev in copula),
        int(subj in first),
        int(subj in singular),
        int(subj in plural),
        int(prev == subj and subj != 0),
        int(bool(past.intersection(key))),
        int(bool(present.intersection(key))),
        int(bool(right) and right[0] in first | plural | singular),
        *hints(w, prev, subj),
        *hints(v, prev, subj),
    ]


def enriched(part, subset=None):
    x, m = load(part)
    rows = read(part)
    exclude = set()
    if part == "train":
        exclude = {
            tuple(r["ids"])
            for p in [
                "dev",
                "devscan",
                "test",
                "testscan",
                "externalmasks",
                "tense",
                "dialogue_eval",
            ]
            for r in read(p)
        }
    take = np.ones(len(m), bool) if subset is None else np.isin(m[:, 1], subset)
    x = x[take]
    m = m[take]
    feats = []
    selected = set(subset) if subset is not None else None
    for n, pair in enumerate(texts(rows)):
        if selected is not None and n not in selected:
            continue
        for side, s in enumerate(pair):
            for _, w, key in targets(s):
                if key in exclude:
                    continue
                for v in choices(w):
                    if v == w:
                        continue
                    j = len(feats)
                    assert (
                        m[j, 1] == n
                        and m[j, 2] == side
                        and x[j, 38] == role(w)
                        and x[j, 39] == role(v)
                    )
                    feats.append(extra(w, v, key))
    assert len(feats) == len(m)
    return np.column_stack((x, np.asarray(feats, "f"))), m


def sample():
    ids = np.random.default_rng(8791).choice(len(read("train")), 1800, replace=False)
    a, u = enriched("spoken-train")
    b, v = enriched("train", ids)
    assert len(a) > len(b)
    conversations = read("spoken-train")
    synthetic = sum(row["topic"] == "synthetic" for row in conversations)
    assert len(conversations) > len(ids)
    return (
        np.vstack((a, b)),
        np.r_[u[:, 3], v[:, 3]],
        {
            "real_dialogues": len(conversations) - synthetic,
            "synthetic_dialogues": synthetic,
            "ewt": len(ids),
            "conversation_edits": len(a),
            "ewt_edits": len(b),
        },
    )
