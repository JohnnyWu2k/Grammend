"""Construct a sample of unique masked verb contexts from public-domain books."""

import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from prepare import root, vocab

books = root.parent / "books"
here = Path("fiction")
lex = json.loads(
    subprocess.check_output(
        [
            "bun",
            "-e",
            'import {ENGLISH_VERBS} from "../../src/data/english-verbs";console.log(JSON.stringify(ENGLISH_VERBS))',
        ]
    )
)
groups = {}
for v in lex:
    if v["base"] == "be":
        continue
    forms = list(
        dict.fromkeys(v[k] for k in ("base", "third", "past", "participle", "ing"))
    )
    for w in forms:
        groups.setdefault(w, forms)
for forms in [["is", "are", "am"], ["was", "were"]]:
    for w in forms:
        groups[w] = forms


@lru_cache(None)
def token(w):
    return vocab.get(w, 100)


def context(key):
    i = key.index(103)
    return tuple(
        ([0] * 4 + list(key[1:i]))[-4:] + (list(key[i + 1 : -1]) + [0] * 4)[:4]
    )


def samples(text):
    # Keep paragraph boundaries, punctuation and auxiliaries. Unknown words use the
    # BERT UNK id. Reject ambiguous bare forms following a determiner.
    for para in re.split(r"\n\s*\n", text.lower().replace("’", "'")):
        if len(para) < 32 or "gutenberg" in para or "produced by" in para:
            continue
        words = re.findall(r"[a-z0-9]+|[^\s]", para)
        if len(words) < 7:
            continue
        ids = [0] * 4 + list(map(token, words)) + [0] * 4
        for i, w in enumerate(words):
            g = groups.get(w)
            if not g or i == 0 or words[i - 1] == "'":
                continue
            if (
                words[i - 1]
                in ("the", "a", "an", "my", "your", "our", "his", "her", "their", "its")
                and w == g[0]
            ):
                continue
            key = tuple(ids[i : i + 4] + ids[i + 5 : i + 9])
            if sum(v not in (0, 100) for v in key) < 5:
                continue
            yield key, token(g[0]), len(g), g.index(w)


def build():
    manifest = json.loads((here / "books.json").read_text())
    seen = set()
    for split in ["dev", "devscan", "test", "testscan"]:
        for row in json.loads((root / (split + ".json")).read_text()):
            seen.add(context(row["ids"]))
    for line in Path("../english-holdout.tsv").read_text().splitlines():
        for s in line.split("\t"):
            for key, *_ in samples(s):
                seen.add(key)
    rng = np.random.default_rng(4021)
    stats = {}
    for split, limit in [
        ("holdout", 15000),
        ("development", 15000),
        ("train", 1000000),
    ]:
        parts = []
        names = []
        for entry in manifest:
            if entry["split"] != split:
                continue
            blob = (books / (entry["id"] + ".txt")).read_bytes()
            assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
            rows = []
            for key, lemma, n, y in samples(blob.decode("utf-8-sig")):
                if key in seen:
                    continue
                seen.add(key)
                rows.append((*key, lemma, n, y))
            names.append(entry["id"])
            parts.append(np.array(rows, dtype="uint16").reshape(-1, 11))
        counts = np.array([len(a) for a in parts])
        print(split, len(names), sum(counts), flush=True)
        assert sum(counts) >= limit
        take = rng.choice(sum(counts), limit, replace=False)
        kept = np.bincount(
            np.searchsorted(counts.cumsum(), take, side="right"), minlength=len(names)
        )
        arr = np.concatenate(parts)[take]
        np.save(books / (split + ".npy"), arr)
        stats[split] = {
            "contexts": limit,
            "unique_available": int(sum(counts)),
            "books": dict(zip(names, kept.tolist())),
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        }
    (here / "sample.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    build()
