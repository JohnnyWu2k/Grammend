"""Build a verb-time contrast set. Split before corrupting, by EWT document or frame."""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from prepare import root, window
from tense8.grammar import forms, render
from .cases import cases, here


def corpus():
    for split in ("dev", "train"):
        for block in (root / (split + ".conllu")).read_text().split("\n\n"):
            source = re.search(r"^# sent_id = (.+)-\d+$", block, re.M)
            line = re.search(r"^# text = (.+)$", block, re.M)
            if not line or not source:
                continue
            text = line[1]
            if not 25 <= len(text) <= 155 or re.search(r"http|www|@|\d{5}", text):
                continue
            tokens = [t.split("\t") for t in block.splitlines() if re.match(r"^\d+\t", t)]
            for i, t in enumerate(tokens):
                if t[4] not in ("VBZ", "VBP", "VBD") or t[2] not in forms or "Typo=Yes" in t[5]:
                    continue
                word = t[1]
                if not word.islower() or not i or text.count(word) != 1:
                    continue
                start = text.index(word)
                if not text[start-1].isspace():
                    continue
                yield split, source[1], text, start, word, int(t[4] == "VBD")
                break


# Each frame and each verb-object scenario belongs to only one partition.
train_actions = """write the financial summary
take a break near the entrance
find another route
work on the new design
review the safety policy
drive across campus
meet a client
bring extra towels
paint the bedroom
buy fresh produce
make an appointment
sign the form
prepare a meal
leave the parking lot
speak at a conference
check the details
deliver a parcel
change the schedule
send us a photo
finish the assignment
close the store
play the piano
give a presentation
build a prototype
clean the garage
read a novel
hold a private meeting
study the data
join the discussion
win the race
run the business
teach a course
cook some rice
wear a uniform
watch the news
look for a job
use the printer
order the special
sell local goods
help with the project
go to the beach
fly to Chicago
test the device
start a business
walk to the market
eat some fruit
return from abroad
receive an award
pay the bill
fix the lock"""
dev_actions = """ride the bus
wash the dishes
talk to a lawyer
see a specialist
invite friends over
draw a diagram
open the museum
drink coffee
visit the lake
answer the question
move to Scotland
create a poster"""

# Past and present signals by aspect. The same events occur on both timelines.
train_frames = {
    (0, 1): ["Yesterday, {}.", "{} last month.", "Three years ago, {}.", "In 1998, {}.",
             "At that time, {}.", "The other day, {}.", "{} last weekend.", "Back in 2013, {}.",
             "Once the meeting ended, {}.", "During the summer of 2003, {}.", "{} yesterday evening."],
    (0, 0): ["These days, {}.", "Nowadays, {}.", "At present, {}.", "{} regularly now.",
             "Currently, {}.", "On most days, {}.", "As a rule, {}.", "Now {}."],
    (1, 1): ["At nine yesterday, {}.", "{} when the power failed.", "Last spring, {}.",
             "When the siren sounded, {}.", "At that moment, {}.", "While {}, the door opened.",
             "Two hours ago, {}.", "{} at this time last month."],
    (1, 0): ["{} right now.", "Currently, {}.", "At the moment, {}.", "Right now, {}.",
             "Look, {}!", "At present, {}.", "{} now.", "As we speak, {}."],
    (2, 1): ["By the time he returned, {}.", "{} before the trip began.", "By March 1996, {}.",
             "Before the strike started, {}.", "{} when the news arrived.", "By then, {}."],
    (2, 0): ["So far, {} twice.", "Since April, {}.", "To date, {}.", "{} three times so far.",
             "Up to this point, {}.", "{} six times since May."],
    (3, 1): ["{} for an hour when the bus arrived.", "By that time, {} for days.",
             "Before the shop closed, {} for hours.", "At this time yesterday, {} for a week."],
    (3, 0): ["{} since Monday.", "{} for several days now.", "Since last month, {}.",
             "For the past week, {} and the work continues."],
}
dev_frames = {
    (0, 1): ["{} last Tuesday.", "Five months ago, {}.", "In 2020 {}."],
    (0, 0): ["These days {} every week.", "At present {} on Fridays."],
    (1, 1): ["{} when the dog barked.", "Yesterday, at lunchtime, {}."],
    (1, 0): ["At this moment, {}.", "Listen, {} right now!"],
    (2, 1): ["{} before the show ended.", "By the time I arrived, {}."],
    (2, 0): ["{} twice so far this month.", "Since June, {}."],
    (3, 1): ["{} for a week when the letter came."],
    (3, 0): ["{} since dinner."],
}


def generated():
    rng = random.Random(3917)
    for split, frames, actions, count in (("dev", dev_frames, dev_actions, 25),
                                          ("train", train_frames, train_actions, 63)):
        for (aspect, past), prompts in frames.items():
            for frame in prompts:
                for _ in range(count):
                    subject = rng.choice(["she", "he", "I", "we", "you", "they", "the assistant",
                                          "our partners", "the students", "my brother", "the director"])
                    person = "first" if subject == "I" else "plural" if subject in (
                        "we", "they", "you", "our partners", "the students") else "third"
                    base, obj = rng.choice(actions.splitlines()).split(" ", 1)
                    phrase = render(base, 4 * past + aspect, person)
                    if not aspect and forms[base]["past"] == base:
                        continue
                    if aspect in (1, 3) and base in ("find", "win", "receive", "see"):
                        continue
                    clause = " ".join([subject, phrase, obj])
                    text = frame.format(clause)
                    start = text.index(clause) + len(subject) + 1
                    yield split, "frames-" + frame, text[0].upper() + text[1:], start, phrase.split()[0], past


def shingles(text):
    words = re.findall("[a-z0-9]+", text.lower())
    return set(zip(words, words[1:], words[2:])) or {tuple(words)}


class Index:
    def __init__(self):
        self.sets = []
        self.lookup = defaultdict(list)

    def overlaps(self, text):
        query = shingles(text)
        for i in {i for gram in query for i in self.lookup.get(gram, ())}:
            other = self.sets[i]
            if len(query & other) >= .65 * len(query | other):
                return True
        return False

    def add(self, text):
        grams = shingles(text)
        for gram in grams:
            self.lookup[gram].append(len(self.sets))
        self.sets.append(grams)


def build():
    from spoken.benchmark import controls
    seen = Index()
    keys = set()
    for s in [s for _, a, b in cases() for s in (a, b)] + controls:
        seen.add(s)
        for m in re.finditer(r"\b[a-z]+\b", s):
            keys.add(tuple(window(s, *m.span())))
    rows = list(corpus()) + list(generated())
    partitions = {}
    for split in ("dev", "train"):
        out = []
        docs = set()
        for part, doc, text, i, word, past in rows:
            if split != part:
                continue
            key = tuple(window(text, i, i + len(word)))
            if key in keys or seen.overlaps(text):
                continue
            assert text[i:i+len(word)] == word
            keys.add(key)
            seen.add(text)
            docs.add(doc)
            out.append(dict(ids=key, text=text, i=i, word=word, past=past, source=doc.split("-")[0]))
        partitions[split] = docs
        body = json.dumps(out).encode()
        (root / f"time-{split}.json").write_bytes(body)
        print(split, len(out), len(docs), Counter(r["source"] for r in out), hashlib.sha256(body).hexdigest())
    assert not partitions["train"] & partitions["dev"]


if __name__ == "__main__":
    build()
