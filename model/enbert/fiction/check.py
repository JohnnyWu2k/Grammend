"""Verify the sample, evaluate thresholds jointly, and never update a git ref."""

import hashlib
import json

import numpy as np

from .corpus import books, context, here, root


def read(name):
    return json.loads((here / name).read_text())


def validate():
    seen = set()
    stats = read("sample.json")
    manifest = read("books.json")
    assert len({r["id"] for r in manifest}) == len(manifest)
    for split, n in [("holdout", 15000), ("development", 15000), ("train", 1000000)]:
        rows = np.load(books / (split + ".npy"))
        result = stats[split]
        assert rows.shape == (n, 11) and n == sum(result["books"].values())
        assert set(result["books"]) == {
            r["id"] for r in manifest if r["split"] == split
        }
        assert hashlib.sha256(rows.tobytes()).hexdigest() == result["sha256"]
        assert (rows[:, 9] <= 5).all() and (rows[:, 10] < rows[:, 9]).all()
        old = len(seen)
        seen.update(row.tobytes() for row in rows[:, :8])
        assert len(seen) == old + n
    for part in ["dev", "devscan", "test", "testscan", "tense"]:
        for row in json.loads((root / (part + ".json")).read_text()):
            assert np.asarray(context(row["ids"]), dtype="uint16").tobytes() not in seen
    for name in ["context", "tense"]:
        with np.load(here / (name + ".npz")) as model:
            assert all(np.isfinite(p).all() for p in model.values())
    for name in ["control", "combined"]:
        result = read("test.json")[name]
        assert result["policy"] == read("dev.json")[name]["policy"]
        for mode in ["review", "strict_budget"]:
            counts = result[mode]
            overall = counts["all"]
            for metric, value in overall.items():
                assert value == sum(
                    counts[k][metric] for k in ("verb", "spelling", "usage")
                )
            assert (
                overall["pairs"] == 1149
                and 0 <= overall["strict"] <= overall["hits"] <= 1149
            )
            assert 0 <= overall["flags"] <= 1149
            meets = (
                100 * overall["hits"] >= 95 * overall["pairs"]
                and 100 * overall["flags"] < 3 * overall["pairs"]
            )
            print(name, mode, overall, "meets both targets:", meets)


if __name__ == "__main__":
    validate()
