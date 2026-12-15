"""Explain misses without changing any model parameters or thresholds."""

import json
from collections import Counter, defaultdict

from fit import ids
from scan import targets, texts

from .bench import datasets
from .examples import here
from .rank import choose, forms
from .tense import design

rows, lookup = datasets("external")
model = json.loads((here / "specialists.json").read_text())
gate = json.loads((here / "dev.json").read_text())["specialists"]["policy"]["review"][1]
blend = json.loads((here / "blend.json").read_text())["specialists"]
out = defaultdict(Counter)
for r, (s, wrong) in zip(rows, texts(rows)):
    stats = out[r["kind"]]
    stats["total"] += 1
    match = [(w, key) for i, w, key in targets(wrong) if i == r["start"] and w in forms]
    if not match:
        stats["not_scanned"] += 1
        continue
    ((w, key),) = match
    x = lookup[key]
    assert w == r["wrong"]
    if r["kind"] == "tense" and 100 not in [ids(w), ids(r["word"])]:
        f, y = design([dict(**r, other=w, past=r["tag"] == "VBD")], [x])
        stats["paired_total"] += 1
        stats["paired_hits"] += int(
            (f[0] @ blend["weights"] + blend["bias"] > 0) == y[0]
        )
    best, g = choose(w, key, x, model)
    if best == r["word"]:
        stats["hit" if g >= gate else "right_below_threshold"] += 1
    else:
        stats["other_above_threshold" if g >= gate else "other_below_threshold"] += 1
expected = json.loads((here / "external.json").read_text())["specialists"]["review"]
for kind, c in out.items():
    assert c["hit"] == expected[kind]["hits"]
print(dict(out))
(here / "diagnosis.json").write_text(json.dumps(out, indent=2) + "\n")
