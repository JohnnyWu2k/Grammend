"""Build distinct masked contexts with alternative temporal anchors."""

import gzip
import hashlib
import json
import random
import struct

from .grammar import cache, folder, forms, names, root, vector

frames = [
    "every morning|before breakfast|on weekdays|every weekend|each night",
    "right now|at this moment|as we speak|at present|just now",
    "so far today|already this week|twice so far|once this month|three times so far",
    "since dawn|for hours now|since last week|since early this morning|for months now",
    "yesterday|last week|two days ago|last sunday|in 2009",
    "when i arrived|when the bell rang|when we called|when it started raining|when the lights went out",
    "by then|before we arrived|by that afternoon|by last friday|before the storm hit",
    "for hours before lunch yesterday|since dawn when we arrived|for months before it closed|for weeks before that day|for days before we came",
    "tomorrow|next friday|next week|in two weeks|next month",
    "at this time tomorrow|this time next week|when you arrive tomorrow|all afternoon tomorrow|at noon tomorrow",
    "by tomorrow|by next month|by next friday|by the coming weekend|by this time tomorrow",
    "for hours by noon tomorrow|for months by next june|for weeks by next friday|for days by tomorrow morning|for years by next month",
]
hold = [
    "every other day",
    "at the moment",
    "twice this year",
    "since monday",
    "last night",
    "when the phone rang",
    "by yesterday evening",
    "for ages before i arrived",
    "next year",
    "this time tomorrow",
    "by next year",
    "for months by next year",
]
actions = """
build houses
write reports
teach english
train dogs
visit patients
check tickets
clean rooms
paint walls
prepare meals
test engines
review papers
study history
answer questions
edit videos
wash cars
fix bikes
update records
organize events
compare prices
deliver food
create games
sell books
draw maps
practice music
learn french
develop software
eat lunch
drive trucks
pack boxes
print posters
carry supplies
watch birds
make toys
send letters
cook dinner
buy food
give talks
play tennis
read books
take pictures
grow flowers
manage projects
discuss plans
meet clients
count votes
lead tours
teach math
write stories
build robots
clean windows
paint houses
train horses
study physics
test software
prepare reports
review applications
edit photos
check orders
wash dishes
visit schools
deliver letters
fix computers
make coffee
play games
draw pictures
sell tickets
send packages
cook meals
learn spanish
develop tools
organize meetings
practice english
pack bags
drive buses
create videos
answer calls
watch films
read papers
buy supplies
give lessons
manage teams
discuss problems
meet students
grow vegetables
take notes
study art
compare results
print books
build schools
write letters
clean offices
paint pictures
test cars
review records
prepare food
check reports
teach science
visit friends
make clothes
""".strip().splitlines()


def pools(test):
    subjects = [
        f"{d} {a} {n}"
        for d in ["the", "our", "their", "my", "his", "her", "your"]
        for a in [
            "new",
            "young",
            "local",
            "senior",
            "junior",
            "first",
            "other",
            "former",
            "best",
            "favorite",
            "regular",
            "experienced",
            "older",
            "american",
            "british",
            "canadian",
            "french",
            "german",
            "australian",
        ]
        for n in [
            "friend",
            "friends",
            "neighbor",
            "neighbors",
            "colleague",
            "colleagues",
            "partner",
            "partners",
            "assistant",
            "assistants",
            "student",
            "students",
            "teacher",
            "teachers",
            "brother",
            "sister",
            "cousin",
            "cousins",
            "team",
            "teams",
            "employee",
            "employees",
            "volunteer",
            "volunteers",
            "worker",
            "workers",
            "member",
            "members",
            "manager",
            "managers",
        ]
    ]
    if test:
        subjects = [
            n + " " + s
            for n in [
                "alice",
                "tom",
                "mary",
                "bill",
                "john",
                "james",
                "sarah",
                "anna",
                "lisa",
                "david",
                "peter",
                "linda",
            ]
            for s in ["", "and i", "and you", "and sam"]
        ]
    for y, line in enumerate(hold if test else frames):
        for cue in line.split("|"):
            for front in [True, False]:
                left = [
                    vector(((cue + " , " if front else "") + s).split(), [], "be")[:6]
                    for s in subjects
                ]
                right = []
                for action in actions:
                    base, obj = action.split()
                    assert base in forms, base
                    for extra in (
                        ["", " at home", " in town", " with friends", " at work"]
                        if front
                        else [""]
                    ):
                        right.append(
                            vector(
                                [],
                                (
                                    (obj + extra if front else obj + " " + cue) + " ."
                                ).split(),
                                base,
                            )[6:]
                        )
                yield y, left, right


def build():
    seen = set()
    stats = json.loads((cache / "stats.json").read_text())
    pack = struct.Struct("<13HB").pack
    for part in [
        "dev",
        "test",
        "devscan",
        "testscan",
        "externalmasks",
        "tense",
        "dialogue_eval",
    ]:
        for r in json.loads((root / (part + ".json")).read_text()):
            ids = r["ids"]
            i = ids.index(103)
            seen.add(
                pack(
                    *([0] * 6 + ids[1:i])[-6:], *(ids[i + 1 : -1] + [0] * 6)[:6], 0, 0
                )[:24]
            )
    digest = hashlib.sha256()
    train = ["ewt", "books", "wiki0", "wiki1"]
    for part, d in stats.items():
        with gzip.open(cache / (part + ".gz")) as f:
            raw = f.read()
        if part in train:
            digest.update(raw)
        n = len(seen)
        seen.update(raw[i : i + 24] for i in range(0, len(raw), 27))
        assert len(seen) - n == d["total"]
    rng = random.Random(832)
    for part, total in [
        ("challenge", 2400),
        ("synthetic", 8000000 - sum(stats[p]["total"] for p in train)),
    ]:
        counts = [0] * 12
        options = list(pools(part == "challenge"))
        with gzip.open(cache / (part + ".gz"), "wb", compresslevel=1) as f:
            for i in range(total):
                y, left, right = options[i % len(options)]
                for _ in range(1000):
                    row = pack(*rng.choice(left), *rng.choice(right), y)
                    if row[:24] not in seen:
                        break
                else:
                    raise ValueError(y)
                seen.add(row[:24])
                counts[y] += 1
                f.write(row)
                if part == "synthetic":
                    digest.update(row)
        stats[part] = {"total": total, "labels": counts}
        print(part, total, flush=True)
    train.append("synthetic")
    (folder / "sampling.json").write_text(
        json.dumps(
            {
                "train": train,
                "sha256": digest.hexdigest(),
                "labels": names,
                "counts": [
                    sum(stats[p]["labels"][i] for p in train) for i in range(12)
                ],
                "sources": stats,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
