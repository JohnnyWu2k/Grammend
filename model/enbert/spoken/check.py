"""Check split isolation, unchanged paired controls, sampling and frozen metrics."""

import hashlib
import json

import numpy as np

from paired.benchmark import qualifies
from paired.train import folder, read
from prepare import root
from scan import targets, texts

from .corpus import here


def check():
    info = json.loads((here / "data.json").read_text())
    manifest = json.loads((here / "development.json").read_text())
    sampling = manifest["sampling"]
    assert sampling["dialogues"] > sampling["written"]
    assert sampling["spoken_candidates"] > sampling["written_candidates"]
    seen = set()
    domains = set()
    for part in ["test", "dev", "train"]:
        stem = "spoken-" + part
        assert (
            hashlib.sha256((root / (stem + ".json")).read_bytes()).hexdigest()
            == info[part]["sha256"]
        )
        rows = read(stem)
        assert len(rows) == info[part]["pairs"]
        contexts = {k for pair in texts(rows) for s in pair for _, _, k in targets(s)}
        assert contexts.isdisjoint(seen)
        seen.update(contexts)
        topics = set(info[part]["topics"])
        assert topics.isdisjoint(domains)
        domains.update(topics)
        with np.load(root / ("pairs-" + stem + ".npz")) as f:
            assert f["x"].shape[1] == 71 and np.isfinite(f["x"]).all()
    for name in [
        "train",
        "negative",
        "modern",
        "paired",
        "dev",
        "test",
        "devscan",
        "testscan",
        "externalmasks",
        "tense",
        "dialogue_eval",
    ]:
        assert seen.isdisjoint(tuple(r["ids"]) for r in read(name))
    stats = json.loads((here / "report.json").read_text())
    for path in [here, folder]:
        assert (
            stats["digests"][path.name]
            == hashlib.sha256((path / "model.json").read_bytes()).hexdigest()
        )
    assert stats["qualified"] == qualifies(stats["test"]["all"])
    assert len(seen) == len(read("spoken"))
    print(
        "Verified sampling, disjoint topics and masks, model hashes and fixed release gate."
    )


if __name__ == "__main__":
    check()
