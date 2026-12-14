"""Separate tense diagnostic. Score an attested past form against its present counterpart."""

import hashlib
import json
import re

import numpy as np

from fit import data, ids
from prepare import window

from .corpus import books, context, groups, lex, root, token

bybase = {v["base"]: v for v in lex}
be = {"is": "was", "are": "were", "am": "was", "was": "is", "were": "are"}


def prepare(training=False):
    source = books / "pud.conllu"
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == "8c23ea47522ca67cca7d1783e536aaa11e01a4b28465b9c40b7d222bf64863d2"
    )
    seen = {
        tuple(r["ids"]) for p in ["modern", "train", "negative"] for r in data(p)[0]
    }
    train = np.load(books / "train.npy")
    keyset = {tuple(row) for row in train[:, :8]}
    if training:
        source = root / "train.conllu"
        seen = set()
        keyset = set()
    rows = []
    for block in source.read_text().split("\n\n"):
        m = re.search("^# text = (.+)", block, re.MULTILINE)
        if not m:
            continue
        s = m[1]
        tokens = [
            line.split("\t") for line in block.splitlines() if re.match(r"^\d+\t", line)
        ]
        for i, w, base, pos, tag, feat, *_ in tokens:
            if (
                pos not in ["VERB", "AUX"]
                or tag not in ["VBP", "VBZ", "VBD"]
                or w not in groups
            ):
                continue
            if not w.isalpha() or w != w.lower():
                continue
            spans = list(re.finditer(r"\b" + w + r"\b", s))
            if len(spans) != 1:
                continue
            if w in be:
                other = be[w]
            elif base in bybase:
                v = bybase[base]
                if tag == "VBD":
                    sub = [
                        f
                        for f in tokens
                        if f[6] == i and f[7] in ["nsubj", "nsubj:pass"]
                    ]
                    if len(sub) != 1:
                        continue
                    subject = sub[0]
                    if "Number=Sing" in subject[5] and subject[1].lower() not in [
                        "i",
                        "you",
                    ]:
                        other = v["third"]
                    elif "Number=Plur" in subject[5] or subject[1].lower() in [
                        "i",
                        "you",
                    ]:
                        other = base
                    else:
                        continue
                else:
                    other = v["past"]
            else:
                continue
            if other == w or ids(w) == 100 or ids(other) == 100:
                continue
            key = tuple(window(s, *spans[0].span()))
            if key in seen or context(key) in keyset:
                continue
            seen.add(key)
            rows.append({"ids": key, "word": w, "other": other, "past": tag == "VBD"})
            break
    if training:
        return rows
    (root / "tense.json").write_text(json.dumps(rows))
    print("PUD", len(rows), sum(r["past"] for r in rows), flush=True)


def rows_for_tense(split):
    x = np.load(books / (split + ".npy"))
    # Labels describe observed surface forms, not gold tense tags. Regular past
    # and participle share a spelling. Merge both be paradigms before fitting.
    labels = np.full((30522, 5), -1, dtype="i")
    for w, g in groups.items():
        if g[0] != w or token(w) == 100:
            continue
        if w in ["is", "was"]:
            labels[token(w), : len(g)] = int(w == "was")
            continue
        v = bybase[w]
        if v["past"] in [w, v["third"]]:
            continue
        for j, s in enumerate(g):
            if s == v["past"]:
                labels[token(w), j] = 1
            elif s in [w, v["third"]]:
                labels[token(w), j] = 0
    y = labels[x[:, 8], x[:, 10]]
    x = x[y >= 0]
    x[:, 10] = y[y >= 0]
    x[:, 9] = 2
    x[x[:, 8] == token("was"), 8] = token("is")
    return x


def train():
    from .model import fit

    fit(rows_for_tense("train"), rows_for_tense("development"), "tense", 3)


if __name__ == "__main__":
    prepare()
    train()
