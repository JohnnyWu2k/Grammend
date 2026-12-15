"""Index clean and corrupted training sentences; never encode test data as training pairs."""

import json

from prepare import root
from scan import targets, texts


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def main():
    known = {tuple(r["ids"]) for p in ["train", "negative", "modern"] for r in read(p)}
    extra = {}
    for clean, wrong in texts(read("train")):
        for s in [clean, wrong]:
            for _, _, key in targets(s):
                if key not in known:
                    extra[key] = {"ids": key}
    print("new contexts", len(extra), flush=True)
    (root / "paired.json").write_text(json.dumps(list(extra.values())))


if __name__ == "__main__":
    main()
