"""Fail closed if the primary gain or the predeclared preservation checks fail."""
import json
from .cases import here


def passes(old, new):
    for name, row in old.items():
        assert row["n"] == new[name]["n"] and row["clean"] == new[name]["clean"]
    for data in [old, new]:
        assert data["tense"]["n"] == 68
        for row in data.values():
            assert row["hit"] + row["other"] + row["miss"] == row["n"]
            assert 0 <= row["exact"] <= row["hit"] and 0 <= row["flags"] <= row["clean"]
    prior, current = old["tense"]["exact"], new["tense"]["exact"]
    originals = ["tense", "agreement", "clean"]
    delta = sum(new[g]["flags"] - old[g]["flags"] for g in originals)
    speech = new["speech"]
    return (
        prior > 0 and 4 * current >= 5 * prior
        and all(new[g]["exact"] >= old[g]["exact"] for g in ("legacy", "agreement"))
        and delta <= 1
        and 100 * (old["speech"]["exact"] - speech["exact"]) <= speech["n"]
        and 100 * (speech["flags"] - old["speech"]["flags"]) <= speech["clean"]
        and all(new[g]["flags"] <= old[g]["flags"] for g in ("legacy", "spoken"))
    )


if __name__ == "__main__":
    previous, candidate = [json.loads((here / (s + ".json")).read_text()) for s in ("baseline", "result")]
    for category, before in previous.items():
        after = candidate[category]
        print(category, before["n"], before["exact"], after["exact"],
              before["clean"], before["flags"], after["flags"])
    if not passes(previous, candidate):
        raise SystemExit("Preservation or gain check failed")
    print("PASS")
