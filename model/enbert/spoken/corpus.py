"""Taskmaster spoken dialogue samples, split by source/domain before corruption."""

import hashlib
import json
import random
import re
import subprocess
from collections import Counter
from pathlib import Path

from fit import choices, lex
from paired.prepare_pairs import read
from prepare import root
from scan import targets, texts
from specialists.rank import forms

here = Path("spoken")
sources = [
    (
        "TM-1-2019/woz-dialogs.json",
        "cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f",
    ),
    (
        "TM-2-2020/data/hotels.json",
        "975b0242f1e37ea1ab94ccedd7e0d6ee5831599d5df1f16143e71110d6c6006a",
    ),
]


def obtain(index):
    path = root / f"tm{index}.json"
    slug, digest = sources[index - 1]
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/master/"
                + slug,
                "-o",
                str(path),
            ],
            check=True,
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected Taskmaster version")
    return json.loads(raw)


templates = [
    (
        "You coming? I'm gonna {}.",
        "bring snacks|call Sam|take the bus|leave soon|ask around|walk home",
    ),
    (
        "Wanna {}? I've got time.",
        "hang out|meet up|play tennis|grab lunch|go shopping|watch a movie",
    ),
    (
        "How's Mum? She feels {} now.",
        "better|great|fine|all right|much better|a bit tired",
    ),
    (
        "Need help? My brother usually does the {}.",
        "dishes|laundry|shopping|cooking|cleaning|ironing",
    ),
    (
        "Any homework? We have to finish the {} tonight.",
        "essay|project|report|reading|worksheet|presentation",
    ),
    ("Where's Jo? She's gonna catch the {}.", "bus|train|tram|coach|ferry|shuttle"),
    (
        "Did you call {}? Yeah, I left a message.",
        "the office|the shop|the bank|the hotel|the school|the clinic",
    ),
    (
        "Can I pay by card? Sure, we take {} too.",
        "cash|checks|cheques|gift cards|vouchers|coupons",
    ),
    (
        "You wanna {}? I've just finished work.",
        "talk|chat|get dinner|grab a coffee|go out|catch up",
    ),
    (
        "Is the {} ready? Yep, I sent it yesterday.",
        "draft|quote|schedule|budget|invoice|contract",
    ),
    (
        "Tea or coffee? I'll have {}.",
        "tea|coffee|a latte|a flat white|an espresso|a cappuccino",
    ),
    ("Who's on the phone? It's my {}.", "dad|mom|mum|sister|boss|friend"),
]


def generated():
    for frame, nouns in templates:
        for noun in nouns.split("|"):
            yield frame.format(noun)


def dialogues(part, rng):
    source = obtain(2 if part == "test" else 1)
    rng.shuffle(source)
    for r in source:
        topic = r["instruction_id"].split("-")[0]
        if part != "test" and (topic == "coffee") != (part == "dev"):
            continue
        turns = [u["text"].strip().replace("’", "'") for u in r["utterances"]]
        examples = []
        for j, s in enumerate(turns):
            if not 16 <= len(s) <= 100:
                continue
            if (
                j
                and rng.random() < 0.3
                and len(turns[j - 1]) < 50
                and turns[j - 1].endswith((".", "?", "!"))
            ):
                s = turns[j - 1] + " " + s
            if not re.search(r"[0-9@\[\]<>]|https?://|www\.", s):
                examples.append(s)
        rng.shuffle(examples)
        yield r["conversation_id"], topic, examples


def options(s, rng):
    candidates = []
    for m in re.finditer(r"(?<![\w'-])[a-z]+(?![\w'-])", s):
        w = m[0]
        if w in forms:
            for v in forms[w]:
                if w != v:
                    candidates.append(
                        (
                            "auxiliary"
                            if w
                            in [
                                "is",
                                "am",
                                "are",
                                "was",
                                "were",
                                "do",
                                "did",
                                "does",
                                "have",
                                "has",
                                "had",
                            ]
                            else "verb",
                            m,
                            v,
                        )
                    )
        elif w in (
            "a",
            "an",
            "there",
            "their",
            "then",
            "than",
            "too",
            "two",
            "here",
            "right",
        ):
            candidates.extend(("usage", m, v) for v in choices(w) if w != v)
        if w in lex and 5 <= len(w) <= 12:
            i = rng.randrange(1, len(w) - 1)
            v = rng.choice(
                [
                    w[:i] + w[i + 1 :],
                    w[:i] + w[i] + w[i:],
                    w[:i] + w[i + 1] + w[i] + w[i + 2 :],
                    w[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + w[i + 1 :],
                ]
            )
            if v not in lex:
                candidates.append(("spelling", m, v))
    rng.shuffle(candidates)
    return candidates


def build():
    excluded = {
        tuple(r["ids"])
        for name in [
            "train",
            "negative",
            "modern",
            "paired",
            "dev",
            "test",
            "devscan",
            "testscan",
            "externalmasks",
            "tense",
            "dialogue_eval",
        ]
        for r in read(name)
    }
    seen = set()
    contexts = set()
    conversations = set()
    report = {}
    masks = {}
    for part, n in [("test", 500), ("dev", 350), ("train", 3450)]:
        rng = random.Random(513)
        rows = []
        counts = Counter()

        def add(s, topic, rng=rng, counts=counts, rows=rows):
            normalized = re.sub("[^a-z ]", "", s.lower())
            if normalized in seen:
                return False
            opts = options(s, rng)
            if not opts:
                return False
            kind, m, v = min(
                opts,
                key=lambda t: counts[t[0]] / (2 if t[0] in ["verb", "spelling"] else 1),
            )
            row = {
                "text": s,
                "start": m.start(),
                "word": m[0],
                "wrong": v,
                "kind": kind,
                "topic": topic,
            }
            keys = {
                key for pair in texts([row]) for t in pair for _, _, key in targets(t)
            }
            if (
                not keys
                or not keys.isdisjoint(excluded)
                or not keys.isdisjoint(contexts)
            ):
                return False
            for k in sorted(keys):
                masks[k] = {"ids": k}
            seen.add(normalized)
            rows.append(row)
            counts[kind] += 1
            return True

        if part == "train":
            for s in generated():
                add(s, "synthetic")
        for cid, topic, examples in dialogues(part, rng):
            if cid in conversations:
                continue
            conversations.add(cid)
            if any(add(s, topic) for s in examples) and len(rows) >= n:
                break
        contexts.update(masks)
        payload = json.dumps(rows)
        (root / ("spoken-" + part + ".json")).write_text(payload)
        report[part] = {
            "pairs": len(rows),
            "kinds": counts,
            "topics": Counter(r["topic"] for r in rows),
            "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        }
        print(part, report[part], flush=True)
    (root / "spoken.json").write_text(json.dumps(list(masks.values())))
    (here / "data.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(masks), flush=True)


if __name__ == "__main__":
    build()
