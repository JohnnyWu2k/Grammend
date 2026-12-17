"""Generate the browser's in-memory ONNX patch from the verified en.onnx.

Run from the repository root with Python 3.12 and onnx 1.23.2 after models:prepare.
Review the graph, numeric parity and browser tests before accepting another export.
"""
import base64
from hashlib import sha256
import json
from pathlib import Path
import onnx
from onnx import helper, TensorProto

source = Path("public/ai/en.onnx").read_bytes()
digest = sha256(source).hexdigest()
assert digest == "f2c1ce78f723dfa260bf743c56596ddd5097e45081cdffa24820aab900855ed0"
model = onnx.load_from_string(source)
assert model.SerializeToString() == source
graph = model.graph
projection = graph.node[-2]
assert projection.op_type == "MatMul"
hidden = projection.input[0]
assert hidden == "/cls/predictions/transform/LayerNorm/Add_1_output_0"

# Keep the full hidden sequence for the existing tense head. Only the vocabulary
# projection needs a single position. A one-element index preserves tensor rank.
graph.input.append(helper.make_tensor_value_info("mask_index", TensorProto.INT64, [1]))
graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1
projection.input[0] = "masked"
graph.node.insert(len(graph.node) - 2, helper.make_node("Gather", [hidden, "mask_index"], ["masked"], axis=1))

# Reclaim optional node name space so the original ArrayBuffer can be reused.
for node in list(graph.node)[-5:]:
    node.ClearField("name")
padding = len(source) - len(model.SerializeToString())
assert 7 < padding < 125
graph.node[-3].name = "pick" + "_" * (padding - 7)
onnx.checker.check_model(model)
target = model.SerializeToString()
assert len(target) == len(source)

# Move the common initializer region, preserving the matching prefix and suffix.
start = 350000
dest = target.index(source[start:start + 200])
shift = start - dest
end = source.index(b"input_ids", 110700000) - 100
assert source[start:end] == target[dest:end-shift] and shift > 0
first = next(k for k in range(start) if source[k] != target[k])
last = len(source) - next(k for k in range(len(source)) if source[-1-k] != target[-1-k])
while source[start-1] == target[dest-1]:
    start -= 1
    dest -= 1
while source[end] == target[end-shift]:
    end += 1
assert first > 300000 and last - end < 2000
assert source[:first] + target[first:dest] + source[start:end] + target[end-shift:last] + source[last:] == target
patch = {
    "source": digest,
    "move": {"to": dest, "start": start, "end": end},
    "writes": [{"at": a, "bytes": base64.b64encode(target[a:b]).decode()}
               for a, b in [(first, dest), (end-shift, last)]],
}
Path("src/data/english-projection.json").write_text(json.dumps(patch, indent=2) + "\n")
print("Patched graph before exposing the tense output", sha256(target).hexdigest())
