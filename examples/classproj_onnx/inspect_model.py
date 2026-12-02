"""Print the input/output tensor names, shapes and dtypes of a .onnx or .keras model.

    python examples/classproj_onnx/inspect_model.py outputs/<run_dir>/model.onnx
    python examples/classproj_onnx/inspect_model.py outputs/<run_dir>/model.keras

For .onnx it also runs one dummy inference and reports whether the graph meets BRIDGE's
WindowedOnnxInferencer contract: one float32 input [1 or batch, T, 528], one float32
output [1 or batch, 6].

Author: Leonardo M. Ferrisi (BRIDGE / unrbl_ml_pipeline)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def inspect_onnx(path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins, outs = session.get_inputs(), session.get_outputs()
    for v in ins:
        print(f"input   {v.name!r:24s} shape={v.shape} type={v.type}")
    for v in outs:
        print(f"output  {v.name!r:24s} shape={v.shape} type={v.type}")

    ok = (len(ins) == 1 and len(outs) == 1
          and ins[0].type == outs[0].type == "tensor(float)"
          and len(ins[0].shape) == 3 and isinstance(ins[0].shape[1], int) and ins[0].shape[2] == 528
          and len(outs[0].shape) == 2 and outs[0].shape[1] == 6)
    if len(ins) == 1 and len(ins[0].shape) == 3 and isinstance(ins[0].shape[1], int):
        dims = [1 if not isinstance(d, int) else d for d in ins[0].shape]
        y = session.run(None, {ins[0].name: np.zeros(dims, np.float32)})[0]
        print(f"dummy run: input {dims} --> output {list(y.shape)}")
    print("BRIDGE windowed ONNX contract:", "OK" if ok else "NOT MET")

    manifest = path.with_name(path.stem + ".bridge.json")
    if manifest.exists():
        print(f"{manifest.name}: {json.dumps(json.loads(manifest.read_text()))}")
    else:
        print(f"{manifest.name}: MISSING (BRIDGE needs it next to the .onnx)")


def inspect_keras(path):
    import keras

    model = keras.saving.load_model(path, compile=False)
    for t in model.inputs:
        print(f"input   {t.name!r:24s} shape={tuple(t.shape)} dtype={t.dtype}")
    for t in model.outputs:
        print(f"output  {t.name!r:24s} shape={tuple(t.shape)} dtype={t.dtype}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit(__doc__)
    path = Path(argv[0])
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        inspect_onnx(path)
    elif suffix == ".keras":
        inspect_keras(path)
    else:
        sys.exit("Expected a .onnx or .keras file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
