import json

import numpy as np

from .grammar import folder, names, render, spans, tokens
from .model import forward, load, measure, restore


def check():
    info = json.loads((folder / "sampling.json").read_text())
    results = json.loads((folder / "results.json").read_text())
    assert info["labels"] == names and len(names) == 12
    assert sum(info["counts"]) == 8000000 and min(info["counts"]) > 0
    assert sum(info["sources"][s]["total"] for s in info["train"]) == 8000000
    for base in ["write", "go", "work"]:
        for subject, person in [("she", "third"), ("they", "plural"), ("i", "first")]:
            for y in range(12):
                phrase = render(base, y, person)
                assert list(spans(tokens(subject + " " + phrase + "."))) == [
                    (1, 1 + len(phrase.split()), base, y)
                ], (base, phrase)
    assert render("write", 11) == "will have been writing"
    assert render("go", 6) == "had gone"
    assert render("work", 1, "first") == "am working"
    params = restore()
    assert all(np.isfinite(a).all() for a in params) and not params[0][0].any()
    assert sum(a.size for a in params) == results["parameters"]
    for name, m in results["test"].items():
        d = load(name)
        assert np.allclose(forward(params, d["x"][:100])[2].sum(1), 1)
        assert measure(params, d)["correct"] == m["correct"]
    print("Sampling, conjugation, model and held-out counts OK")


if __name__ == "__main__":
    check()
