"""Score contiguous predicates using independent UD POS and auxiliary annotations."""

import json

import numpy as np

from .grammar import folder, forms, root, vector
from .model import load, measure, restore


def candidates(filename="gum-test.conllu"):
    for block in (root / filename).read_text().split("\n\n"):
        rows = [
            line.split("\t")
            for line in block.splitlines()
            if line.split("\t")[0].isdigit()
        ]
        words = [r[1].lower() for r in rows]
        for i, r in enumerate(rows):
            if r[3] != "VERB" or r[2] not in forms:
                continue
            aux = [
                j for j, t in enumerate(rows) if t[6] == r[0] and t[7].startswith("aux")
            ]
            start = i - len(aux)
            if aux != list(range(start, i)) or any(rows[j][7] != "aux" for j in aux):
                continue
            tag = rows[start][4]
            time = {"VBZ": 0, "VBP": 0, "VBD": 1, "MD": 2}.get(tag)
            if time is None or (time == 2 and words[start] != "will"):
                continue
            chain = tuple(rows[j][2] for j in aux[int(time == 2) :])
            aspect = {(): 0, ("be",): 1, ("have",): 2, ("have", "be"): 3}.get(chain)
            if aspect is None:
                continue
            if r[4] != [tag if time != 2 else "VB", "VBG", "VBN", "VBG"][aspect]:
                continue
            yield vector(words[:start], words[i + 1 :], r[2]), time * 4 + aspect


def filtered():
    info = json.loads((folder / "sampling.json").read_text())
    d = np.array(list(candidates()), dtype=[("x", "<u2", 13), ("y", "u1")])
    keys = {row.tobytes()[:24]: i for i, row in enumerate(d)}
    for part in info["train"]:
        trained = load(part)
        for start in range(0, len(trained), 100000):
            chunk = trained[start : start + 100000].tobytes()
            for i in range(0, len(chunk), 27):
                keys.pop(chunk[i : i + 24], None)
    return d[list(keys.values())]


def audit():
    result = measure(restore(), filtered())
    print(result)
    (folder / "gum.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    audit()
