"""Matched training and separate counterfactual pairs with time indicated only in the preceding sentence."""

import itertools
import json
import random

from fiction.corpus import lex
from prepare import root, window

from .examples import loadset


def build():
    verbs = {v["base"]: v for v in lex}
    rng = random.Random(128)
    used = {
        tuple(r["ids"])
        for p in [
            "train",
            "negative",
            "modern",
            "headextra",
            "dev",
            "test",
            "devscan",
            "testscan",
            "tense",
            "externalmasks",
            "matched",
        ]
        for r in loadset(p)
    }
    frames = [
        (
            [
                "check the mail",
                "write a report",
                "sell fruit",
                "give a lecture",
                "open the office",
                "close the door",
                "pay the staff",
                "drive to work",
                "prepare lunch",
                "take the bus",
                "visit the store",
                "bring coffee",
                "call the bank",
                "make tea",
                "meet a client",
                "walk to school",
                "send a reminder",
                "answer questions",
                "teach English",
                "buy supplies",
            ],
            [
                "the director",
                "the clerk",
                "the doctor",
                "my sister",
                "the team",
                "we",
                "they",
                "I",
                "you",
                "the students",
            ],
            [
                ("What happened yesterday?", "What happens every morning?"),
                ("How did the event go last week?", "How does the event usually go?"),
                ("It was a busy morning yesterday.", "Every morning is busy."),
                ("What did you see on Monday?", "What do you see on Mondays?"),
                (
                    "Here is what happened last month.",
                    "Here is what happens every month.",
                ),
                ("This was the routine in 2012.", "This is the routine today."),
                ("Last week was different.", "Here is our regular schedule."),
                ("Tell me what happened last night.", "Tell me what normally happens."),
            ],
            600,
        ),
        (
            [
                "review the contract",
                "finish the task",
                "sign the letter",
                "hold a briefing",
                "return the equipment",
                "start work",
            ],
            [
                "the engineer",
                "my brother",
                "the assistant",
                "the employees",
                "my parents",
                "the officers",
            ],
            [
                ("What took place two weeks ago?", "What takes place each week?"),
                (
                    "Describe the procedure you followed in 2018.",
                    "Describe the procedure you follow nowadays.",
                ),
                (
                    "What occurred the day before yesterday?",
                    "What occurs on a typical weekday?",
                ),
                ("How did things work back then?", "How do things work these days?"),
            ],
            120,
        ),
    ]
    for part, (actions, people, cues, limit) in zip(
        ["dialogue", "dialogue_eval"], frames
    ):
        options = list(itertools.product(actions, people, cues))
        rng.shuffle(options)
        rows = []
        for action, person, anchors in options:
            base, rest = action.split(" ", 1)
            if base not in verbs:
                continue
            v = verbs[base]
            third = people.index(person) < (5 if part == "dialogue" else 3)
            batch = []
            for j, a in enumerate(anchors):
                pos = a + " " + person + " "
                w = v["past"] if j == 0 else v["third"] if third else base
                key = tuple(
                    window(pos + w + " " + rest + ".", len(pos), len(pos) + len(w))
                )
                if key not in used:
                    batch.append(
                        {
                            "word": w,
                            "base": base,
                            "tag": "VBD" if j == 0 else "VBZ" if third else "VBP",
                            "genre": "dialogue",
                            "ids": key,
                        }
                    )
            if len(batch) == 2 and batch[0]["ids"] != batch[1]["ids"]:
                rows.extend(batch)
                used.update(r["ids"] for r in batch)
            if len(rows) >= 2 * limit:
                break
        print(part, len(rows), flush=True)
        (root / (part + ".json")).write_text(json.dumps(rows))


if __name__ == "__main__":
    build()
