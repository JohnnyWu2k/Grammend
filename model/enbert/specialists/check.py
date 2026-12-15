"""Check split isolation, masks, class totals and the two simultaneous release criteria."""

import json

import numpy as np

from fit import data

from .examples import here, loadset
from .heads import samples
from .rank import probabilities


def verify():
    from .suggest import resolve_auxiliary

    assert resolve_auxiliary("had open", {0: (3, "has"), 4: (8, "opened")}) == {
        4: (8, "opened")
    }
    assert resolve_auxiliary("has not write", {0: (3, "had"), 8: (13, "written")}) == {
        8: (13, "written")
    }
    assert resolve_auxiliary("had. Open", {0: (3, "has"), 5: (9, "opened")}) == {
        0: (3, "has"),
        5: (9, "opened"),
    }
    assert resolve_auxiliary("have seen", {0: (4, "has")}) == {0: (4, "has")}
    rows = list(samples())
    keys = {tuple(r["ids"]) for r, x in rows}
    assert (
        len(rows)
        == len(keys)
        == json.loads((here / "training.json").read_text())["unique"]
    )
    for part in [
        "test",
        "dev",
        "devscan",
        "testscan",
        "tense",
        "dialogue_eval",
        "externalmasks",
        "negative",
        "train",
    ]:
        assert not keys.intersection(tuple(r["ids"]) for r in loadset(part))
    for part in ["matched", "headextra", "dialogue", "externalmasks", "dialogue_eval"]:
        raw, X = data(part)
        assert (
            X.shape == (len(raw), 768)
            and np.isfinite(X).all()
            and (X != 0).any(1).all()
        )
    for r, x in rows[::19]:
        p = probabilities(x)
        assert np.isclose(p.sum(), 1) and (p >= 0).all()
    for part, n in [("dev", 1224), ("test", 1149), ("external", 520)]:
        results = json.loads((here / (part + ".json")).read_text())
        for name in ["control", "specialists"]:
            assert (
                results[name]["policy"]
                == json.loads((here / "dev.json").read_text())[name]["policy"]
            )
            for mode in ["review", "strict_budget"]:
                stats = results[name][mode]
                all_rows = stats["all"]
                assert (
                    all_rows["pairs"] == n
                    and 0 <= all_rows["strict"] <= all_rows["hits"] <= n
                )
                for k, value in all_rows.items():
                    assert (
                        sum(v[k] for cat, v in stats.items() if cat != "all") == value
                    )
                if part == "test" and name == "specialists":
                    meets = (
                        all_rows["hits"] * 100 >= 95 * n
                        and all_rows["flags"] * 100 < 3 * n
                    )
                    print(mode, "meets both release targets:", meets)
    print("Verified", len(keys), "unique training masks and all evaluation totals.")


if __name__ == "__main__":
    verify()
