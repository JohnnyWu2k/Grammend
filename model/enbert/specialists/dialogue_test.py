"""Require both members of a matched pair to get the time reference right."""

import json

from fit import data

from .examples import here
from .tense import design

if __name__ == "__main__":
    rows, H = data("dialogue_eval")
    cases = []
    for i, r in enumerate(rows):
        assert r["base"] == rows[i ^ 1]["base"]
        cases.append(dict(**r, other=rows[i ^ 1]["word"], past=r["tag"] == "VBD"))
    X, y = design(cases, H)
    models = json.loads((here / "blend.json").read_text())
    out = {}
    for name in ("control", "specialists"):
        m = models[name]
        w = m["weights"]
        hits = (X[:, : len(w)] @ w + m["bias"] > 0) == y
        out[name] = {
            "total": len(hits),
            "hits": int(hits.sum()),
            "both": int(hits.reshape(-1, 2).all(1).sum()),
            "pairs": len(hits) // 2,
        }
    print(out)
    (here / "dialogue.json").write_text(json.dumps(out, indent=2) + "\n")
