"""Freeze full-sentence correction and preservation cases before fitting."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

from fiction.corpus import lex
from prepare import root

here = Path("temporal")
archive = root / "inaugural.zip"
digest = "b3b2cb7bd82697b58ff79c75af20ab963810d191a8c3d1f7c240f98e5d27a895"


def authored():
    for line in (here / "sealed.txt").read_text().splitlines():
        if line.startswith("["):
            kind = line[1:-1]
        elif kind == "clean":
            yield kind, line, line
        else:
            change = re.search(r"\[([a-z]+)\|([a-z]+)\]", line)
            assert change
            yield kind, *(line.replace(change[0], word) for word in change.groups())


def external():
    # Pronouns give an unambiguous agreement target. Recover the source time,
    # even when both readings might be grammatical. At most one edit per sentence.
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    forms = {}
    for verb in lex:
        base, past, third = (verb[k] for k in ("base", "past", "third"))
        if base == past or base in {"do", "be", "have", "read", "lie", "will"}:
            continue
        for subject in ("I", "you", "we", "they", "she", "he", "it"):
            present = third if subject in ("she", "he", "it") else base
            forms[subject.lower(), present] = past
            forms[subject.lower(), past] = present
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            if not path.endswith(".txt") or path < "inaugural/1961":
                continue
            text = z.read(path).decode("utf8", errors="replace")
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                s = " ".join(sentence.split())
                if not 35 <= len(s) <= 155 or "�" in s or s in seen:
                    continue
                for m in re.finditer(r"\b(I|[Yy]ou|[Ww]e|[Tt]hey|[Ss]he|[Hh]e|[Ii]t) ([a-z]+)\b", s):
                    alt = forms.get((m[1].lower(), m[2]))
                    if alt:
                        seen.add(s)
                        yield "speech", s[:m.start(2)] + alt + s[m.end(2):], s
                        break


def cases():
    yield from authored()
    yield from external()
    for line in Path("../english-holdout.tsv").read_text().splitlines():
        yield "legacy", *line.split("\t")


if __name__ == "__main__":
    rows = list(cases())
    print(len(rows), hashlib.sha256(json.dumps(rows).encode()).hexdigest())
