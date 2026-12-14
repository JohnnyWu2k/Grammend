import json
import re

from fit import choices, data, lex, reverse
from prepare import root, window


def targets(s):
    for m in re.finditer(r"\b[a-z]+\b", s):
        w = m[0]
        if s[m.end() : m.end() + 1] in ("'", "’", "-") or s[
            max(0, m.start() - 1) : m.start()
        ] in ("'", "’", "-"):
            continue
        if w in reverse or (4 <= len(w) <= 14 and w not in lex and choices(w)):
            yield m.start(), w, tuple(window(s, *m.span()))


def texts(rows):
    for r in rows:
        s = r["text"]
        i = r["start"]
        yield s, s[:i] + r["wrong"] + s[i + len(r["word"]) :]


def cases(part):
    rows, _ = data(part)
    return list(texts(rows))


if __name__ == "__main__":
    for part in ["dev", "test"]:
        known = {tuple(r["ids"]) for r in data(part)[0]}
        work = {}
        for pair in cases(part):
            for s in pair:
                for i, w, key in targets(s):
                    if key not in known:
                        work[key] = {"ids": key}
        print(part, len(work))
        (root / (part + "scan.json")).write_text(json.dumps(list(work.values())))
