"""Offline comparison of the existing English suggestions with the trained decoder and gate."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from fit import choices, ids
from gate import confidence, word_info
from prepare import assets, root, window
from scan import targets

gate = json.loads(Path("gate.json").read_text())
policy = json.loads(Path("policy.json").read_text())["trained"]


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    @lru_cache(maxsize=128)
    def predict(key):
        x = np.array([key], dtype=np.int64)
        return model.run(
            None, {"input_ids": x, "token_type_ids": x * 0, "attention_mask": x * 0 + 1}
        )[0][0, key.index(103)].copy()

    return predict


def suggestions(s, rules, predict, mode):
    edits = {}
    for rule in rules:
        i, j = rule["start"], rule["end"]
        w = s[i:j].lower()
        opts = rule["replacements"]
        if (
            rule["confidence"] != "high"
            and (rule["category"] == "spelling" or rule.get("reviewOnly"))
            and w.isalpha()
            and all(v.isalpha() and ids(v.lower()) != 100 for v in opts)
        ):
            logits = predict(tuple(window(s, i, j)))

            def score(v, logits=logits):
                return logits[ids(v.lower())]

            best = max(opts, key=score)
            if ids(w) != 100 and score(w) > score(best) + 2:
                continue
            if score(best) > score(opts[0]) + 1:
                opts = [best]
        edits[i] = (j, opts[0])
    if mode != "baseline":
        for i, w, key in targets(s):
            if any(i < end and start < i + len(w) for start, (end, _) in edits.items()):
                continue
            logits = predict(key)

            def logit(v, logits=logits):
                return float(logits[ids(v)]) if ids(v) != 100 else -12.0

            opts = sorted(choices(w), key=logit, reverse=True)
            if not opts or opts[0] == w:
                continue
            v = opts[0]
            sv = logit(v)
            sw = logit(w) if w in opts else -12.0
            runner = logit(opts[1]) if len(opts) > 1 else -12.0
            g = confidence(
                [sv, sw, sv - sw, sv - runner, len(opts), *word_info(w, v)], gate
            )
            if g >= policy[mode]:
                edits[i] = (i + len(w), v)
    return edits


def run(rows):
    rules = json.loads(
        subprocess.check_output(
            ["bun", "rules.ts"], input=json.dumps([s for s, _ in rows]).encode()
        )
    )
    out = {}
    for name, path in [
        ("baseline", assets / "en.onnx"),
        ("review", root / "en-adapted.onnx"),
    ]:
        predict = session(path)
        result = {"errors": 0, "hits": 0, "strict": 0, "clean": 0, "flags": 0}
        for (s, target), base in zip(rows, rules):
            edits = suggestions(s, base, predict, name)
            if target is None:
                print(name, [(s[i:j], v) for i, (j, v) in edits.items()])
                continue
            if s == target:
                result["clean"] += 1
                result["flags"] += int(bool(edits))
            else:
                result["errors"] += 1
                hit = any(s[:i] + v + s[j:] == target for i, (j, v) in edits.items())
                result["hits"] += int(hit)
                result["strict"] += int(hit and len(edits) == 1)
        out[name] = result
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--regression":
        result = run(
            [
                line.split("\t")
                for line in Path("../english-holdout.tsv").read_text().splitlines()
            ]
        )
        print(result)
        Path("regression.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        run([(s, None) for s in sys.argv[1:]])
