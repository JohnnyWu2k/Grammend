"""Merge the compact trained head with the verified ONNX weights for standalone inference."""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx import numpy_helper as nh

from fit import b, data, labels, role
from prepare import assets, root, vocab

A = np.load("adapter.npy")
assert labels == json.loads(Path("decoder.json").read_text())["roles"]
mapping = np.array([role(w) for w in vocab], dtype=np.int64)
assert all(v == i for i, v in enumerate(vocab.values())) and len(mapping) == len(b)
m = onnx.load(assets / "en.onnx")
decoder = m.graph.node[-2]
assert decoder.name == "/cls/predictions/decoder/MatMul"
logits = m.graph.node[-1].output[0]
m.graph.node[-1].output[0] = "original_logits"
m.graph.initializer.extend(
    [
        nh.from_array(np.column_stack((A, np.zeros(len(A), dtype="f"))), "adapter"),
        nh.from_array(mapping, "roles"),
    ]
)
m.graph.node.extend(
    [
        h.make_node("MatMul", [decoder.input[0], "adapter"], ["form_logits"]),
        h.make_node("Gather", ["form_logits", "roles"], ["delta"], axis=2),
        h.make_node("Add", ["original_logits", "delta"], [logits]),
    ]
)
onnx.checker.check_model(m)
dest = root / "en-adapted.onnx"
onnx.save(m, dest)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
sess = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
row = data("dev")[0][0]
x = np.array([row["ids"]], dtype=np.int64)
feeds = {"input_ids": x, "token_type_ids": x * 0, "attention_mask": x * 0 + 1}
adapted = sess.run(None, feeds)[0][0, row["ids"].index(103)]
base = ort.InferenceSession(
    str(assets / "en.onnx"), opts, providers=["CPUExecutionProvider"]
)
original = base.run(None, feeds)[0][0, row["ids"].index(103)]
assert np.isfinite(adapted).all() and np.max(np.abs(adapted - original)) > 1e-5
assert (
    np.max(np.abs(adapted[mapping == len(labels)] - original[mapping == len(labels)]))
    < 1e-4
)
print(dest, dest.stat().st_size)
