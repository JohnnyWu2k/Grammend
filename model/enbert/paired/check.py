"""Regression checks for threshold boundaries, false positives and first choice."""

import hashlib
import json

import numpy as np

from .benchmark import qualifies
from .features import folder
from .train import collect, report, tune


def check():
    assert qualifies({"hits": 1092, "pairs": 1149, "flags": 34})
    for hits, flags in [(1091, 34), (1092, 35)]:
        assert not qualifies({"hits": hits, "pairs": 1149, "flags": flags})
    meta = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 1, 1, 0],
            [1, 0, 1, 0, 0],
            [2, 1, 1, 1, 1],
            [3, 1, 1, 0, 2],
            [4, 1, 0, 0, 2],
        ]
    )
    cube = collect(np.array([1.0, 2.0, 3.0, 2.0, 1.0, 1.0]), meta, 2)
    assert cube[0, 1, 0] < -100 and cube[0, 2, 0] == 3
    rows = [{"kind": "verb"}, {"kind": "usage"}]
    r = report(cube, rows, {"review": tune(cube, 0)})["review"]["all"]
    assert r["hits"] == 1 and not r["flags"]
    result = json.loads((folder / "report.json").read_text())
    assert (
        result["sha256"]
        == hashlib.sha256((folder / "model.json").read_bytes()).hexdigest()
    )
    assert result["qualified"] == qualifies(result["test"]["review"]["all"])
    for part, n in [("dev", 1224), ("test", 1149), ("external", 520)]:
        for stats in result[part].values():
            assert stats["all"]["pairs"] == n
    print("Verified model digest, blind selection, held-out counts and release gate.")


if __name__ == "__main__":
    check()
