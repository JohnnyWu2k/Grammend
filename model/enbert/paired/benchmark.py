"""Apply frozen policies to all candidates without any changes to the evaluation rows."""

import hashlib
import json

import numpy as np

from gate import confidence

from .features import folder
from .train import collect, load, read, report


def qualifies(stats):
    return (
        stats["pairs"] == 1149
        and 100 * stats["hits"] >= 95 * stats["pairs"]
        and 100 * stats["flags"] < 3 * stats["pairs"]
    )


def check():
    raw = (folder / "model.json").read_bytes()
    model = json.loads(raw)
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "policy": model["policy"]}
    for part in ["dev", "test", "external"]:
        x, m = load(part)
        rows = read(part)
        scores = np.array([confidence(f, model) for f in x])
        cube = collect(scores, m, len(rows))
        result[part] = report(cube, rows, model["policy"])
        if part == "dev":
            dev = json.loads((folder / "development.json").read_text())
            assert (
                next(
                    e["dev"]
                    for e in dev["experiments"]
                    if e["leaves"] == model["leaves"]
                )
                == result[part]
            )
        print(
            part,
            result[part]["review"]["all"],
            result[part]["relaxed"]["all"],
            flush=True,
        )
    result["qualified"] = qualifies(result["test"]["review"]["all"])
    (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    check()
