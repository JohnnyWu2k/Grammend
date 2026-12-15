import sys

import numpy as np

from fit import data
from prepare import root
from specialists.bench import datasets

from .features import dataset
from .prepare_pairs import read


def extract(part):
    excluded = set()
    if part == "train":
        excluded = {
            tuple(r["ids"])
            for p in [
                "dev",
                "devscan",
                "test",
                "testscan",
                "externalmasks",
                "tense",
                "dialogue_eval",
            ]
            for r in read(p)
        }
        lookup = {}
        for p in ["train", "negative", "modern", "paired"]:
            samples, h = data(p)
            lookup.update((tuple(r["ids"]), x) for r, x in zip(samples, h))
        rows = read(part)
    else:
        rows, lookup = datasets(part)
    x, m = dataset(rows, lookup, excluded)
    assert np.isfinite(x).all()
    print(part, len(rows), x.shape, m[:, 3].sum(), flush=True)
    np.savez_compressed(root / ("pairs-" + part + ".npz"), x=x, m=m)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        extract(split)
