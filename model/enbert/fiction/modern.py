"""Additional fully labelled verb contexts from the official EWT training split."""

import json
import re

from fit import data
from prepare import window

from .corpus import groups, root


def build():
    excluded = {
        tuple(r["ids"])
        for p in ["dev", "devscan", "test", "testscan", "train", "negative"]
        for r in data(p)[0]
    }
    ignore = {
        s
        for line in (root.parent.parent / "english-holdout.tsv")
        .read_text()
        .splitlines()
        for s in line.strip().split("\t")
    }
    rows = []
    for block in (root / "train.conllu").read_text().split("\n\n"):
        line = re.search(r"^# text = (.+)", block, re.MULTILINE)
        if not line or line[1] in ignore:
            continue
        s = line[1]
        if len(s) > 250 or re.search(r"http|@|www\.", s):
            continue
        tags = {}
        for raw in block.splitlines():
            f = raw.split("\t")
            if len(f) == 10 and f[0].isdigit():
                tags.setdefault(f[1], set()).add(f[3] if "Typo=Yes" not in raw else "X")
        for m in re.finditer(r"\b[a-z]+\b", s):
            w = m[0]
            if (
                w not in groups
                or w not in tags
                or s[m.end() : m.end() + 1] in ("'", "’", "-")
            ):
                continue
            ids = tuple(window(s, *m.span()))
            if ids in excluded:
                continue
            excluded.add(ids)
            rows.append({"word": w, "verb": tags[w] <= {"VERB", "AUX"}, "ids": ids})
    (root / "modern.json").write_text(json.dumps(rows))
    print(len(rows), sum(r["verb"] for r in rows), flush=True)


if __name__ == "__main__":
    build()
