"""Keep raw text and feature matrices outside Git."""

import hashlib
import json

import numpy as np

from fit import data
from paired.features import dataset
from paired.prepare_pairs import read
from prepare import root

from .corpus import here


def extract():
    samples, h = data("spoken")
    lookup = {tuple(r["ids"]): v for r, v in zip(samples, h)}
    assert np.isfinite(h).all() and (h.any(axis=1)).all()
    manifest = json.loads((here / "data.json").read_text())
    for part in ["train", "dev", "test"]:
        key = "spoken-" + part
        assert (
            hashlib.sha256((root / (key + ".json")).read_bytes()).hexdigest()
            == manifest[part]["sha256"]
        )
        rows = read(key)
        x, m = dataset(rows, lookup, set())
        assert np.isfinite(x).all()
        np.savez_compressed(root / ("pairs-" + key + ".npz"), x=x, m=m)
        print(part, x.shape, m[:, 3].sum(), flush=True)


if __name__ == "__main__":
    extract()
