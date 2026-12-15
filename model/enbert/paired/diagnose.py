"""Development-only error decomposition and recall bounds for candidate ranking."""

import json
from collections import Counter, defaultdict

import numpy as np

from gate import confidence

from .features import folder
from .train import collect, load, read


def diagnose():
    x, meta = load("dev")
    rows = read("dev")
    model = json.loads((folder / "model.json").read_text())
    scores = np.array([confidence(f, model) for f in x])
    cube = collect(scores, meta, len(rows))
    threshold = np.asarray(model["policy"]["review"])
    proposed = set(meta[meta[:, 3] == 1, 1])
    categories = defaultdict(Counter)
    for n, r in enumerate(rows):
        category = r["kind"]
        if n not in proposed:
            reason = "missing"
        elif cube[n, 1].max() < -1e5:
            reason = "outranked"
        elif (cube[n, 1] < threshold).all():
            reason = "abstained"
        else:
            reason = "hit"
        categories[category][reason] += 1
        categories[category]["flags"] += int((cube[n, 0] >= threshold).any())
    flags = {
        name: int((cube[:, 0, i] >= threshold[i]).sum())
        for i, name in enumerate(["unknown", "verb", "usage"])
    }
    result = {"target": categories, "flag_source": flags}
    print(result)
    (folder / "diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    diagnose()
