import json

from fit import data, lex
from prepare import root
from scan import targets

rows, _ = data("train")
excluded = {
    tuple(r["ids"])
    for split in ["dev", "test", "devscan", "testscan"]
    for r in data(split)[0]
}
out = []
for r in rows:
    for i, w, key in targets(r["text"]):
        if key in excluded or tuple(r["ids"]) == key:
            continue
        excluded.add(key)
        out.append({"ids": key, "word": w})
# Include all uncommon words, and sample common contexts separately.

out = [r for j, r in enumerate(out) if r["word"] not in lex or j % 7 == 0]
print(len(out), flush=True)
(root / "negative.json").write_text(json.dumps(out))
