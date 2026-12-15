"""Offline English review with one masked encoder pass per distinct candidate window."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from evaluate import gate
from fit import W, b
from gate import candidate, confidence
from prepare import assets, vocab
from scan import targets
from suggest import suggestions

from .corpus import groups, here
from .fuse import A, masked, pick
from .model import load


def encoder():
    model = onnx.load(assets / "en.onnx")
    layer = model.graph.node[-2]
    assert layer.name == "/cls/predictions/decoder/MatMul"
    layer_name = layer.input[0]
    del model.graph.node[-2:]
    del model.graph.output[:]
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(
            layer_name, onnx.TensorProto.FLOAT, ["batch", "seq", 768]
        )
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )

    @lru_cache(maxsize=128)
    def run(key):
        x = np.array([key], dtype=np.int64)
        return session.run(
            None, {"input_ids": x, "attention_mask": x * 0 + 1, "token_type_ids": x * 0}
        )[0][0, key.index(103)].copy()

    return run


def correct(texts, mode):
    thresholds = json.loads((here / "dev.json").read_text())["combined"]["policy"][mode]
    params = load()
    model = json.loads((here / "combined.json").read_text())
    return review(
        texts, thresholds, lambda w, key, x: pick(w, key, masked(x), params, model)
    )


def review(texts, thresholds, verb_picker):
    base = json.loads(
        subprocess.check_output(["bun", "rules.ts"], input=json.dumps(texts).encode())
    )
    run = encoder()
    from fit import role

    mapping = np.array([role(w) for w in vocab])

    def predict(key):
        x = run(key)
        return W @ x + b + np.append(x @ A, 0.0)[mapping]

    for s, rules in zip(texts, base):
        edits = suggestions(s, rules, predict, "baseline")
        for i, w, key in targets(s):
            if any(i < end and start < i + len(w) for start, (end, _) in edits.items()):
                continue
            x = run(key)
            if w in groups:
                v, g = verb_picker(w, key, x)
            else:
                c = candidate(w, x, A)
                if not c:
                    continue
                v, f = c
                g = confidence(f, gate)
            if g >= thresholds[int(w in groups)]:
                edits[i] = (i + len(w), v)
        yield edits


def cli(correct, here):
    if sys.argv[1] == "--regression":
        rows = [
            s.split("\t")
            for s in Path("../english-holdout.tsv").read_text().splitlines()
        ]
        out = {}
        for mode in ["review", "strict_budget"]:
            result = {"errors": 0, "hits": 0, "strict": 0, "clean": 0, "flags": 0}
            for (s, target), edits in zip(rows, correct([r[0] for r in rows], mode)):
                if s == target:
                    result["clean"] += 1
                    result["flags"] += int(bool(edits))
                else:
                    result["errors"] += 1
                    hit = any(
                        s[:i] + v + s[j:] == target for i, (j, v) in edits.items()
                    )
                    result["hits"] += int(hit)
                    result["strict"] += int(hit and len(edits) == 1)
            out[mode] = result
        print(out)
        (here / "regression.json").write_text(json.dumps(out, indent=2) + "\n")
    else:
        for s, edits in zip(sys.argv[1:], correct(sys.argv[1:], "review")):
            print(s, [(s[i:j], v) for i, (j, v) in sorted(edits.items())])


if __name__ == "__main__":
    cli(correct, here)
