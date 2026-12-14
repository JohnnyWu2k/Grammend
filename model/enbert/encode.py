"""Expose the decoder input at each mask, keeping the downloaded encoder frozen."""

import json
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

from prepare import assets, root

m = onnx.load(assets / "en.onnx")
node = m.graph.node[-2]
assert node.name == "/cls/predictions/decoder/MatMul"
m.graph.input.append(
    onnx.helper.make_tensor_value_info(
        "indices", onnx.TensorProto.INT64, ["batch_size", 2]
    )
)
m.graph.node.insert(
    len(m.graph.node) - 2,
    onnx.helper.make_node("GatherND", [node.input[0], "indices"], ["masked"]),
)
m.graph.node[-2].input[0] = "masked"
del m.graph.output[0].type.tensor_type.shape.dim[1]
m.graph.output.append(
    onnx.helper.make_tensor_value_info(
        "masked", onnx.TensorProto.FLOAT, ["batch_size", 768]
    )
)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
session = ort.InferenceSession(
    m.SerializeToString(), opts, providers=["CPUExecutionProvider"]
)
del m
for part in sys.argv[1:]:
    rows = json.loads((root / (part + ".json")).read_text())
    out = np.lib.format.open_memmap(
        root / (part + ".npy"), mode="w+", shape=(len(rows), 768), dtype="float32"
    )
    ix = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    t = time.time()
    for j in range(0, len(ix), 32):
        g = ix[j : j + 32]
        x = np.zeros((len(g), len(rows[g[-1]]["ids"])), np.int64)
        for k, i in enumerate(g):
            x[k, : len(rows[i]["ids"])] = rows[i]["ids"]
        out[g] = session.run(
            ["masked"],
            {
                "input_ids": x,
                "token_type_ids": np.zeros_like(x),
                "attention_mask": (x != 0).astype(np.int64),
                "indices": np.array(
                    [[k, rows[i]["ids"].index(103)] for k, i in enumerate(g)], np.int64
                ),
            },
        )[0]
        if j % 1024 == 0:
            print(part, j, len(ix), round(time.time() - t, 1), flush=True)
    out.flush()
