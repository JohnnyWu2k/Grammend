"""Supplementary word protection for conservative review suggestions."""

import re
from functools import lru_cache

from prepare import root


def dictionary():
    words = set()
    for filename in ["en.dic", "gb.dic"]:
        for line in (root / filename).read_text().splitlines():
            word, _, flags = line.partition("/")
            word = word.lower()
            words.add(word)
            stem = re.sub("e$", "", word)
            if "S" in flags:
                words.add(word + "s")
                if word.endswith(("s", "ch", "sh", "x", "z")):
                    words.add(word + "es")
                if word.endswith("y"):
                    words.add(word[:-1] + "ies")
            if "G" in flags:
                words.add(stem + "ing")
            if "D" in flags:
                words.add(stem + "ed")
                if word.endswith("y"):
                    words.add(word[:-1] + "ied")
            if "R" in flags:
                words.add(stem + "er")
            if "T" in flags:
                words.add(stem + "est")
            if "Y" in flags:
                words.add(word + "ly")
    return words


known = dictionary()


@lru_cache(None)
def novelty(w):
    return int(w not in known)
