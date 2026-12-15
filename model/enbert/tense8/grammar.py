"""English active verb phrases. Class = time * 4 + aspect."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from fiction.corpus import lex
from prepare import root, vocab

folder = Path("tense8")
cache = root.parent / "t8"
names = [
    f"{t}_{a}"
    for t in ("present", "past", "future")
    for a in ("simple", "progressive", "perfect", "perfect_progressive")
]
forms = {v["base"]: dict(v) for v in lex}
forms["be"].update(third="is")
# Add complete, regularly inflected paradigms observed in the training split.
counts = defaultdict(lambda: defaultdict(Counter))
for line in (root / "train.conllu").read_text().splitlines():
    f = line.split("\t")
    if (
        len(f) != 10
        or f[3] != "VERB"
        or f[2] in forms
        or not re.fullmatch("[a-z]+", f[2])
        or not re.fullmatch("[a-z]+", f[1])
        or "Typo=Yes" in line
    ):
        continue
    counts[f[2]][f[4]][f[1]] += 1
for w, d in counts.items():
    if not all(d[k] for k in ("VBZ", "VBD", "VBN", "VBG")):
        continue
    third, past, pp, ing = [
        d[k].most_common(1)[0][0] for k in ("VBZ", "VBD", "VBN", "VBG")
    ]
    if w in vocab and past == pp and past.endswith("ed") and ing.endswith("ing"):
        forms[w] = {
            "base": w,
            "third": third,
            "past": past,
            "participle": pp,
            "ing": ing,
        }


def render(base, label, person="third"):
    v = forms[base]
    time, aspect = divmod(label, 4)
    be = (
        {"third": "is", "plural": "are", "first": "am"}[person]
        if time == 0
        else ("were" if person == "plural" else "was")
        if time == 1
        else "will be"
    )
    have = (
        ("has" if person == "third" else "have")
        if time == 0
        else "had"
        if time == 1
        else "will have"
    )
    if aspect == 1:
        return be + " " + v["ing"]
    if aspect == 2:
        return have + " " + v["participle"]
    if aspect == 3:
        return have + " been " + v["ing"]
    if base == "be":
        return be
    if time == 2:
        return "will " + base
    return v["past"] if time else v["third"] if person == "third" else base


phrases = defaultdict(dict)
for base, v in forms.items():
    for label in range(12):
        if base == "be" and label % 4 in (1, 3):
            continue
        if label in (0, 4) and v["past"] == base:
            continue
        for person in ("third", "plural", "first"):
            s = render(base, label, person).split()
            phrases[s[0]][tuple(s[1:])] = (base, label)
lengths = {w: sorted({len(k) for k in d}, reverse=True) for w, d in phrases.items()}
skip = {
    "to",
    "would",
    "could",
    "should",
    "may",
    "might",
    "must",
    "shall",
    "can",
    "do",
    "does",
    "did",
    "have",
    "had",
    "has",
    "is",
    "am",
    "are",
    "was",
    "were",
    "been",
    "be",
    "being",
    "will",
    "'",
    "the",
    "an",
    "a",
    "their",
    "my",
    "its",
    "your",
    "our",
    "his",
    "her",
}
determiners = {"the", "an", "a", "their", "my", "its", "your", "our", "his", "her"}
subjects = {
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "it",
    "there",
    "here",
    "who",
    "which",
    "that",
    "this",
    "these",
    "those",
    "what",
    "where",
    "why",
    "how",
    "when",
}


def spans(words):
    end = 0
    for i, w in enumerate(words):
        if i < end or w not in lengths:
            continue
        for n in lengths[w]:
            found = phrases[w].get(tuple(words[i + 1 : i + 1 + n]))
            if not found:
                continue
            base, label = found
            end = i + n + 1
            if end > len(words):
                continue
            prev = words[i - 1] if i else ""
            after = words[end] if end < len(words) else ""
            if prev in skip:
                break
            if n == 0:
                if w == base and prev not in subjects and not prev.endswith("s"):
                    break
                if w in ("am", "are", "is", "was", "were", "had", "has", "have") and (
                    after.endswith(("ing", "ed", "en"))
                    or after in ("been", "not", "just", "already", "never")
                ):
                    break
                if prev in [".", "!", "?", ",", ";", '"'] or not prev:
                    break
            yield i, end, base, label
            break


pattern = re.compile(r"[a-z]+|[0-9]+|[^\sa-z0-9]")


def tokens(s):
    return pattern.findall(s.lower().replace("’", "'"))


def vec(words):
    return [vocab.get(w, 100) for w in words]


def vector(left, right, base):
    return tuple(
        ([0] * 6 + vec(left[-6:]))[-6:]
        + (vec(right[:6]) + [0] * 6)[:6]
        + [vocab.get(base, 100)]
    )
