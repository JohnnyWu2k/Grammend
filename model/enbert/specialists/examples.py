"""Align EWT labels with cached masks. GUM is evaluation only."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from fiction.corpus import groups, lex
from prepare import root, window
from scan import targets

here = Path("specialists")
bybase = {v["base"]: v for v in lex}


def parsed(path):
    for block in path.read_text().split("\n\n"):
        line = re.search("^# text = (.+)", block, re.MULTILINE)
        doc = re.search("^# sent_id = (.+)", block, re.MULTILINE)
        if (
            not line
            or not doc
            or not 15 <= len(line[1]) <= 240
            or re.search(r"http|@|www\.", line[1])
        ):
            continue
        s = line[1]
        genre = (
            doc[1].split("_")[1] if doc[1].startswith("GUM_") else doc[1].split("-")[0]
        )
        tokens = [r.split("\t") for r in block.splitlines() if re.match(r"^\d+\t", r)]
        opts = []
        for i, w, base, pos, tag, feat, *_ in tokens:
            if (
                pos not in ("VERB", "AUX")
                or tag not in ("VBD", "VBP", "VBZ", "VBG", "VBN", "VB")
                or not re.fullmatch("[a-z]+", w)
            ):
                continue
            spans = list(re.finditer(r"(?<![\w'’-])" + w + r"(?![\w'’-])", s))
            if len(spans) != 1:
                continue
            a, b = spans[0].span()
            sub = [f for f in tokens if f[6] == i and f[7] in ("nsubj", "nsubj:pass")]
            third = None
            if len(sub) == 1:
                if (
                    sub[0][1].lower() in ["i", "we", "they", "you"]
                    or "Number=Plur" in sub[0][5]
                ):
                    third = False
                elif "Number=Sing" in sub[0][5]:
                    third = True
            opts.append(
                {
                    "word": w,
                    "base": base,
                    "tag": tag,
                    "start": a,
                    "ids": window(s, a, b),
                    "third": third,
                    "genre": genre,
                }
            )
        yield s, opts


def errors(r):
    w = r["word"]
    tag = r["tag"]
    v = bybase.get(r["base"])
    if w not in groups or not v:
        return
    if tag in ("VBZ", "VBP", "VBD"):
        if w in ("is", "are", "was", "were"):
            yield (
                "agreement",
                {"is": "are", "are": "is", "was": "were", "were": "was"}[w],
            )
            yield "tense", {"is": "was", "are": "were", "was": "is", "were": "are"}[w]
        elif r["base"] != "be":
            if tag != "VBD":
                yield "agreement", v["third"] if tag == "VBP" else v["base"]
                yield "tense", v["past"]
            elif r["third"] is not None:
                yield "tense", v["third"] if r["third"] else v["base"]
    elif r["base"] != "be":
        if tag in ("VBG", "VBN"):
            yield "participle", v["base"]
        elif tag == "VB":
            yield "base", v["third"]


def loadset(part):
    return json.loads((root / (part + ".json")).read_text())


def build():
    assert (
        hashlib.sha256((root / "gum-test.conllu").read_bytes()).hexdigest()
        == "fe95c0e744f81cdf2a307ce522604ecc05cd359c7c6d1abaa3a46c85d024f34c"
    )
    excluded = {
        tuple(r["ids"])
        for p in ["dev", "test", "devscan", "testscan", "tense"]
        for r in loadset(p)
    }
    cached = {
        tuple(r["ids"]) for p in ["train", "negative", "modern"] for r in loadset(p)
    }
    blocked = {
        s
        for line in Path("../english-holdout.tsv").read_text().splitlines()
        for s in line.split("\t")
    }
    seen = set()
    rng = random.Random(55273)
    aug = []
    for s, opts in parsed(root / "train.conllu"):
        if s in blocked:
            continue
        for r in opts:
            key = tuple(r["ids"])
            if key in seen or key in excluded:
                continue
            seen.add(key)
            aug.append(r)
    rng.shuffle(aug)
    extra = [r for r in aug if tuple(r["ids"]) not in cached][:3200]
    selected = cached | {tuple(r["ids"]) for r in extra}
    used = [r for r in aug if tuple(r["ids"]) in selected]
    (root / "headextra.json").write_text(json.dumps(extra))
    (root / "labels.json").write_text(json.dumps(used))
    print(len(used), Counter(r["genre"] for r in used), flush=True)
    held = []
    counts = Counter()
    masks = {}
    for s, opts in parsed(root / "gum-test.conllu"):
        if s in blocked:
            continue
        options = [
            (r, k, w)
            for r in opts
            for k, w in errors(r)
            if w != r["word"]
            and w in groups
            and tuple(r["ids"]) not in seen
            and tuple(r["ids"]) not in cached
        ]
        if not options:
            continue
        rng.shuffle(options)
        r, k, w = min(options, key=lambda t: counts[t[1]])
        if counts[k] >= 130:
            continue
        counts[k] += 1
        held.append(dict(**r, text=s, wrong=w, kind=k))
        seen.add(tuple(r["ids"]))
        wrong = s[: r["start"]] + w + s[r["start"] + len(r["word"]) :]
        for t in [s, wrong]:
            for _, _, key in targets(t):
                masks[key] = {"ids": key}
    print(counts, len(masks), flush=True)
    (root / "external.json").write_text(json.dumps(held))
    (root / "externalmasks.json").write_text(json.dumps(list(masks.values())))


if __name__ == "__main__":
    build()
