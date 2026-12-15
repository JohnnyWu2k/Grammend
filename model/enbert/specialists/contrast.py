"""Matched present/past examples for the tense head only."""

import json
import random

from fiction.corpus import lex
from prepare import root, window

from .examples import loadset


def build():
    rng = random.Random(2289)
    bybase = {v["base"]: v for v in lex}
    frames = [
        "send the report",
        "write a summary",
        "check the request",
        "read the budget",
        "take a short break",
        "open the office",
        "close the shop",
        "answer the phone",
        "pay the bills",
        "work at home",
        "walk to school",
        "meet the client",
        "make a decision",
        "drive to work",
        "call the doctor",
        "buy groceries",
        "report the results",
        "publish the figures",
        "review the plan",
        "help the students",
        "deliver the mail",
        "eat dinner",
        "bring a camera",
        "clean the room",
        "sell tickets",
        "watch the news",
        "discuss the price",
        "build a website",
        "give a talk",
        "finish the project",
        "hold a meeting",
        "visit the park",
        "ask for directions",
        "teach a class",
        "start the meeting",
        "prepare the presentation",
        "sign the contract",
        "go to the library",
        "return the keys",
        "use the system",
    ]
    subjects = [
        "I",
        "we",
        "you",
        "they",
        "she",
        "he",
        "the manager",
        "the teacher",
        "the director",
        "the new employee",
        "the students",
        "the officers",
        "my friends",
        "the members of the team",
        "the head of the department",
        "our colleagues",
        "the company",
        "the assistant",
    ]
    past = [
        "yesterday",
        "last night",
        "two days ago",
        "last Monday",
        "last month",
        "last year",
        "a week ago",
        "earlier this morning",
        "in 2019",
        "the day before yesterday",
    ]
    present = [
        "usually",
        "normally",
        "regularly",
        "often",
        "always",
        "generally",
        "frequently",
        "sometimes",
        "typically",
        "routinely",
    ]
    excluded = {
        tuple(r["ids"])
        for p in [
            "dev",
            "test",
            "devscan",
            "testscan",
            "tense",
            "labels",
            "externalmasks",
        ]
        for r in loadset(p)
    }
    out = []
    for _ in range(5000):
        frame = rng.choice(frames)
        base, rest = frame.split(" ", 1)
        if base not in bybase:
            continue
        v = bybase[base]
        sub = rng.choice(subjects)
        third = sub in subjects[4:10] + subjects[14:15] + subjects[16:]
        if v["past"] == base:
            continue
        t = rng.choice(past)
        l, r = (
            (t + ", " + sub + " ", " " + rest + ".")
            if rng.random() < 0.5
            else (sub + " ", " " + rest + " " + t + ".")
        )
        p = rng.choice(present)
        batch = []
        for before, after, w, tag in [
            (l, r, v["past"], "VBD"),
            (
                sub + " " + p + " ",
                " " + rest + ".",
                v["third"] if third else base,
                "VBZ" if third else "VBP",
            ),
        ]:
            key = tuple(window(before + w + after, len(before), len(before) + len(w)))
            if key not in excluded:
                batch.append(
                    {
                        "word": w,
                        "base": base,
                        "tag": tag,
                        "ids": key,
                        "genre": "matched",
                    }
                )
        if len(batch) == 2:
            out.extend(batch)
            excluded.update(tuple(r["ids"]) for r in batch)
        if len(out) >= 2000:
            break
    print("matched", len(out), flush=True)
    (root / "matched.json").write_text(json.dumps(out))


if __name__ == "__main__":
    build()
