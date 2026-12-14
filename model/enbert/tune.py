import json
from pathlib import Path

import numpy as np

from evaluate import cache, scan, summary


def tune(scans):
    candidates = [
        (t, summary(scans, t)["all"]) for t in [i / 4 for i in range(-32, 81)]
    ]

    def pick(cap, metric="strict"):
        valid = [(t, c) for t, c in candidates if c["flags"] <= cap * c["pairs"]]
        return max(valid, key=lambda z: (z[1][metric], -z[1]["flags"]))[0]

    return {
        "recall": pick(0.10, "hits"),
        "review": pick(0.10),
        "conservative": pick(0.02),
    }


if __name__ == "__main__":
    a = np.load("adapter.npy")
    lookup = cache("dev")
    policies = {}
    for name, m in [("baseline", np.zeros_like(a)), ("trained", a)]:
        rows = list(scan("dev", m, lookup))
        policies[name] = tune(rows)
        for k, v in policies[name].items():
            print(name, k, v, summary(rows, v)["all"])
    Path("policy.json").write_text(json.dumps(policies, indent=2) + "\n")
