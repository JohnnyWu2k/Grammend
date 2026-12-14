"""Prepare independent English EWT examples, without using BERT predictions to select cases."""

import json
import random
import re
import subprocess
from pathlib import Path

root = Path("../.corpus/enbert")
assets = Path("../../public/ai")
vocab = {
    s: i for i, s in enumerate((assets / "en.txt").read_text().rstrip("\n").split("\n"))
}


def pieces(s):
    out = []
    for w in re.findall(r"[a-z0-9]+|[^\s]", s.lower()):
        ids = []
        while w:
            for i in range(len(w), 0, -1):
                tok = ("##" if ids else "") + w[:i]
                if tok in vocab:
                    ids.append(vocab[tok])
                    w = w[i:]
                    break
            else:
                ids = [100]
                break
        out.extend(ids)
    return out


def window(s, a, b):
    left = pieces(s[max(0, a - 96) : a])[-12:]
    right = pieces(s[b : b + 96])[:12]
    return [101] + left + [103] + right + [102]


def groups():
    verbs = json.loads(
        subprocess.check_output(
            [
                "bun",
                "-e",
                'import {ENGLISH_VERBS} from "../../src/data/english-verbs";console.log(JSON.stringify(ENGLISH_VERBS))',
            ]
        )
    )
    result = {}
    for v in verbs:
        if v["base"] == "be":
            continue
        forms = list(
            dict.fromkeys(v[k] for k in ("base", "third", "past", "participle", "ing"))
        )
        for w in forms:
            result.setdefault(w, forms)
    for group in [
        "is are am",
        "was were",
        "a an",
        "their there",
        "then than",
        "to too two",
        "affect effect",
        "lose loose",
        "peace piece",
        "right write",
        "here hear",
        "read red reed",
        "great grate",
        "weather whether",
        "flour flower",
        "break brake",
        "week weak",
        "meet meat",
        "buy by",
        "sale sail",
        "past passed",
        "accept except",
        "quite quiet",
    ]:
        for w in group.split():
            if w not in ("to", "by"):
                result[w] = group.split()
    return result


forms = groups()


def sentences(part):
    for block in (root / (part + ".conllu")).read_text().split("\n\n"):
        m = re.search("^# text = (.+)", block, re.MULTILINE)
        if not m:
            continue
        s = m[1]
        if not 25 <= len(s) <= 175 or re.search(r"http|@|www\.", s):
            continue
        tags = {}
        for line in block.splitlines():
            f = line.split("\t")
            if len(f) == 10 and f[0].isdigit():
                tags.setdefault(f[1], []).append(f[3])
        yield s, tags


if __name__ == "__main__":
    seen = {
        re.sub(r"\W", "", "".join(line.split("\t")[-1]).lower())
        for line in Path("../english-holdout.tsv").read_text().splitlines()
    }
    lex = set(
        re.findall("[a-z]+", Path("../../src/data/english.generated.ts").read_text())
    ) | set(vocab)
    for part in ["test", "dev", "train"]:
        rng = random.Random(35213)
        rows = []
        for s, tags in sentences(part):
            key = re.sub(r"\W", "", s.lower())
            if key in seen:
                continue
            seen.add(key)
            tokens = list(re.finditer(r"\b[A-Za-z]+\b", s))
            if len(tokens) < 5:
                continue
            opts = {"verb": [], "spelling": [], "usage": []}
            for m in tokens:
                w = m[0]
                if (
                    w != w.lower()
                    or w not in tags
                    or s[m.end() : m.end() + 1] in ("'", "’", "-")
                ):
                    continue
                if (
                    w in forms
                    and any(t in ["AUX", "VERB"] for t in tags[w])
                    and w
                    not in (
                        "of",
                        "read",
                        "break",
                        "meet",
                        "buy",
                        "write",
                        "hear",
                        "lose",
                        "accept",
                        "affect",
                        "passed",
                    )
                ):
                    opts["verb"].append(
                        (m, rng.choice([x for x in forms[w] if x != w]))
                    )
                elif w in forms and w in [
                    "a",
                    "an",
                    "their",
                    "there",
                    "then",
                    "than",
                    "too",
                    "two",
                    "effect",
                    "piece",
                    "right",
                    "here",
                    "great",
                    "weather",
                    "whether",
                    "flour",
                    "flower",
                    "brake",
                    "week",
                    "weak",
                    "meat",
                    "sale",
                    "past",
                    "quite",
                    "quiet",
                ]:
                    opts["usage"].append(
                        (m, rng.choice([x for x in forms[w] if x != w]))
                    )
                if 5 <= len(w) <= 13 and w in lex and not set(tags[w]) & {"PROPN", "X"}:
                    i = rng.randrange(1, len(w) - 1)
                    wrong = rng.choice(
                        [
                            w[:i] + w[i + 1 :],
                            w[:i] + w[i] + w[i:],
                            w[:i]
                            + rng.choice("abcdefghijklmnopqrstuvwxyz")
                            + w[i + 1 :],
                            w[:i] + w[i + 1] + w[i] + w[i + 2 :],
                        ]
                    )
                    if wrong not in lex:
                        opts["spelling"].append((m, wrong))
            cats = [k for k in opts if opts[k]]
            if not cats:
                continue
            cat = rng.choice(cats)
            m, bad = rng.choice(opts[cat])
            rows.append(
                {
                    "text": s,
                    "kind": cat,
                    "start": m.start(),
                    "word": m[0],
                    "wrong": bad,
                    "ids": window(s, *m.span()),
                }
            )
        rng.shuffle(rows)
        print(part, len(rows), {k: sum(x["kind"] == k for x in rows) for k in opts})
        (root / (part + ".json")).write_text(json.dumps(rows))
