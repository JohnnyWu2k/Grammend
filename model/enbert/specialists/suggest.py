import json
import re

from fiction.corpus import lex
from fiction.suggest import cli, review

from .examples import here
from .rank import choose

participles = {v["participle"] for v in lex}


def resolve_auxiliary(text, edits):
    """When fixing the participle, preserve the existing perfect tense."""
    kept = edits.copy()
    for start, (end, new) in edits.items():
        old = text[start:end].lower()
        if {old, new.lower()} not in ({"had", "has"}, {"had", "have"}):
            continue
        gap = re.match(
            r"[ \t]+(?:(?:not|never|already|just|recently|yet)[ \t]+)*",
            text[end:],
            re.IGNORECASE,
        )
        if not gap:
            continue
        following = edits.get(end + gap.end())
        if following and following[1].lower() in participles:
            kept.pop(start)
    return kept


def correct(texts, mode):
    thresholds = json.loads((here / "dev.json").read_text())["specialists"]["policy"][
        mode
    ]
    model = json.loads((here / "specialists.json").read_text())
    results = review(
        texts, thresholds, lambda word, key, x: choose(word, key, x, model)
    )
    for text, edits in zip(texts, results, strict=True):
        yield resolve_auxiliary(text, edits)


if __name__ == "__main__":
    cli(correct, here)
