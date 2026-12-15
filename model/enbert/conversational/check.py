"""Validate feature semantics, selection and immutable operating point."""

import hashlib
import json

from paired.benchmark import qualifies
from paired.features import folder
from spoken.corpus import here as spoken

from .features import extra, here, hints, ids, lexical


def check():
    assert lexical("teh", "the")[4] and not lexical("tip", "top")[4]
    assert hints("has", ids("they"), ids("they"))[7]
    assert not hints("have", ids("they"), ids("they"))[7]
    modal = [101, ids("we"), ids("can"), ids("really"), 103, 102]
    assert extra("go", "goes", modal)[9]
    assert len(extra("go", "goes", modal)) == 45
    assert extra("is", "are", modal)[7] == 1
    results = json.loads((here / "report.json").read_text())
    dev = json.loads((here / "development.json").read_text())
    stats = dev["sampling"]
    assert (
        stats["real_dialogues"] > stats["ewt"]
        and stats["conversation_edits"] > stats["ewt_edits"]
    )
    for p in [folder, spoken, here]:
        assert (
            results["digests"][p.name]
            == hashlib.sha256((p / "model.json").read_bytes()).hexdigest()
        )
    selected = dev["settings"][dev["selected"]]
    assert selected["policy"] == results["policy"]
    for part in ["dev", "spoken-dev"]:
        assert selected["metrics"][part] == results[part]
    assert results["dev"]["all"]["flags"] <= 35
    assert results["qualified"] == qualifies(results["test"]["all"])
    print(
        "Verified context features, sampling, model hashes, development scores and fixed release gate."
    )


if __name__ == "__main__":
    check()
