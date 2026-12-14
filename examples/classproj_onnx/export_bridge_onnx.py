"""Export a trained unrbl_ml_pipeline .keras decoder to a BRIDGE-loadable .onnx.

For a decoder trained on fewer than six DOFs, use --append-zero-dofs to fill the
remaining BRIDGE slots with constant zeros at export time. For a decoder trained on
thumb, index, and middle (in that order), this command exports [thumb, index, middle, 0, 0, 0]:

    python examples/classproj_onnx/export_bridge_onnx.py <run_dir> --append-zero-dofs ring little thumbint

BRIDGE's WindowedOnnxInferencer (src/InferencerProfiles/WindowedOnnxInferencer.ts) needs:
  * one float32 input  [1, T (fixed), N] for N selected features or all 528 EMG features
  * one float32 output [1 or symbolic, 6]
  * a sibling <stem>.bridge.json with layout, inputScale, frameIntervalMs, outputNames

Legacy models train on all 720 KDF features (192 neural + 528 EMG). In these recordings the
192 neural columns are always exactly 0, so this script prepends 192 zeros inside the graph:
BRIDGE feeds 528 EMG features and the trained 720-feature model sees what it saw in training.
For this legacy input width, checked KDFs must have zero neural columns.
Selected-input runs use the ordered KDF columns in config.json to write the corresponding
zero-based Ripple EMG IDs to featureIndices in the companion .bridge.json.

Usage (from the unrbl_ml_pipeline repo root):
    python examples/classproj_onnx/export_bridge_onnx.py outputs/classproj/<run_dir>
    python examples/classproj_onnx/export_bridge_onnx.py outputs/classproj/<run_dir> \\
        --check-kdf data/classproj/LF/TrainingData_20261109-122702_123447.kdf

Author: Leonardo M. Ferrisi (BRIDGE / unrbl_ml_pipeline)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BRIDGE_FEATURES = 528
KDF_FEATURES = 720
NEURAL_FEATURES = KDF_FEATURES - BRIDGE_FEATURES  # 192, columns 0..191
BRIDGE_OUTPUTS = 6
LAYOUT = "feedbackdecode-528"
# FeedbackDecode multiplies the Ripple stream by 0.2 before computing features; BRIDGE's
# Ripple streamer does the same (FEEDBACKDECODE_INPUT_SCALE). KDFs from FeedbackDecode are
# at this scale.
DEFAULT_INPUT_SCALE = 0.2
# One FeedbackDecode frame is 990 NIP ticks at 30 kHz = 33 ms.
NIP_HZ = 30000.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="Run directory from unrbl-train, or a model.keras path")
    p.add_argument("--out", help="Output .onnx path (default: <run_dir>/model.onnx)")
    p.add_argument("--input-scale", type=float, default=DEFAULT_INPUT_SCALE)
    p.add_argument("--frame-interval-ms", type=float,
                   help="Feature frame interval. Default: measured from --check-kdf, else 33")
    p.add_argument("--check-kdf", action="append", default=[],
                   help="KDF used to (1) confirm neural columns are zero, (2) compare ONNX vs Keras "
                        "on real windows. Repeatable.")
    p.add_argument("--append-zero-dofs", nargs="+", metavar="NAME",
                   help="Append constant-zero outputs with these names to fill the six BRIDGE slots.")
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args(argv)


def read_five_section_kdf(path):
    """Return (nip_time [T], features [T,720]) from a 5-section FeedbackDecode KDF."""
    raw = np.fromfile(path, dtype="<f4")
    header = raw[:5].astype(int)
    rows = int(header.sum())
    if header[0] != 1 or header[1] != KDF_FEATURES or (raw.size - 5) % rows:
        raise ValueError(f"{path}: not a 5-section KDF with {KDF_FEATURES} features (header {raw[:5]})")
    values = raw[5:].reshape(-1, rows)
    return values[:, 0].astype(np.float64), values[:, 1:1 + KDF_FEATURES].astype(np.float32)


def resolve_run(run_arg):
    path = Path(run_arg)
    if path.is_dir():
        model_path = path / "model.keras"
        config_path = path / "config.json"
    else:
        model_path = path
        config_path = path.with_name("config.json")
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}")
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    return model_path, config


def bridge_feature_ids(config, trained_width):
    """Recover the ordered Ripple EMG IDs from the columns fed to training."""
    from unrbl_ml_pipeline.training.preprocessing.select_features import candidates

    columns = config.get("data", {}).get("feature_column_indices")
    if columns is None:
        if trained_width in (KDF_FEATURES, BRIDGE_FEATURES):
            return None
        sys.exit("Selected-width export requires data.feature_column_indices in config.json.")
    raw = candidates(columns, KDF_FEATURES)
    if len(raw) != trained_width:
        sys.exit("Training column count in config.json differs from the model input width.")
    if np.array_equal(raw, np.arange(KDF_FEATURES)):
        return None
    if np.any(raw < NEURAL_FEATURES):
        sys.exit("BRIDGE selected inputs must all be EMG columns (192..719 in the KDF).")
    ids = (raw - NEURAL_FEATURES).tolist()
    return None if ids == list(range(BRIDGE_FEATURES)) else ids


def build_bridge_wrapper(model, feature_ids=None, zero_output_count=0):
    """Adapt BRIDGE frames to the ordered inputs of the trained decoder."""
    import keras
    from keras import layers

    if len(model.inputs) != 1 or len(model.outputs) != 1:
        sys.exit("Only single-input, single-output (stateless) models can be exported for BRIDGE.")
    _, window, features = model.inputs[0].shape
    if window is None:
        sys.exit("Model window length is not fixed; BRIDGE needs a fixed T.")
    expected_outputs = BRIDGE_OUTPUTS - zero_output_count
    if len(model.outputs[0].shape) != 2 or model.outputs[0].shape[-1] != expected_outputs:
        sys.exit(f"Expected trained output [batch, {expected_outputs}] for this BRIDGE export, "
                 f"got {model.outputs[0].shape}.")

    width = len(feature_ids) if feature_ids is not None else BRIDGE_FEATURES
    emg = keras.Input(shape=(window, width), batch_size=1, name="emg_features")
    if features == KDF_FEATURES:
        # ZeroPadding1D pads the time axis, so pad features via a transpose round trip.
        x = layers.Permute((2, 1))(emg)                         # [B, 528, T]
        x = layers.ZeroPadding1D(padding=(NEURAL_FEATURES, 0))(x)  # [B, 720, T]
        x = layers.Permute((2, 1))(x)                           # [B, T, 720]
    elif features == width:
        x = emg
    else:
        sys.exit(f"Model expects {features} features; supported: {KDF_FEATURES} or {width}.")
    out = model(x)
    if zero_output_count:
        out = keras.ops.pad(out, ((0, 0), (0, zero_output_count)), constant_values=0)
    return keras.Model(emg, out, name="bridge_windowed_emg"), int(window), int(features)


def export_frozen_onnx(wrapper, window, out_path, opset):
    """Convert through a tf.function so every variable (including the frozen Normalization
    mean/variance) becomes a graph constant. keras Model.export(format="onnx") left those two
    tensors as unfed graph inputs, which BRIDGE rejects.
    """
    import tensorflow as tf
    import tf2onnx

    spec = (tf.TensorSpec((1, window, wrapper.input_shape[-1]), tf.float32, name="emg_features"),)

    @tf.function(input_signature=spec)
    def serve(emg_features):
        return {"kinematics": wrapper(emg_features, training=False)}

    tf2onnx.convert.from_function(serve, input_signature=spec, opset=opset, output_path=str(out_path))

    # Keras 3 layers built from Python constants (Normalization mean/variance) are captured
    # eager tensors, not variables, and tf2onnx emits them as unfed graph inputs. Bind each
    # such input to its captured value as an initializer.
    import onnx
    from onnx import numpy_helper

    concrete = serve.get_concrete_function()
    captured = {}
    for placeholder, value in zip(concrete.graph.internal_captures, concrete.captured_inputs):
        if value.dtype != tf.resource:
            captured[placeholder.name] = value.numpy()
    m = onnx.load(str(out_path))
    keep = []
    for graph_input in m.graph.input:
        if graph_input.name in captured:
            m.graph.initializer.append(numpy_helper.from_array(captured[graph_input.name], graph_input.name))
        else:
            keep.append(graph_input)
    del m.graph.input[:]
    m.graph.input.extend(keep)
    onnx.save(m, str(out_path))


def clean_onnx(path):
    """Keep only the feature tensor as a graph input and give the batch axis a readable name.

    tf2onnx can list initializers (here the frozen normalization mean/variance) as graph
    inputs. ONNX Runtime then reports them in inputMetadata, and BRIDGE rejects any graph
    with more than one input. Constants stay as initializers; only the input list changes.
    """
    import onnx

    m = onnx.load(str(path))
    init_names = {t.name for t in m.graph.initializer}
    real = [i for i in m.graph.input if i.name not in init_names]
    if len(real) != len(m.graph.input):
        del m.graph.input[:]
        m.graph.input.extend(real)
    for value in list(m.graph.input) + list(m.graph.output):
        dim = value.type.tensor_type.shape.dim[0]
        if not dim.HasField("dim_value"):
            dim.dim_param = "batch"
    used = {name for node in m.graph.node for name in node.input}
    unused = [t for t in m.graph.initializer if t.name not in used]
    for t in unused:
        m.graph.initializer.remove(t)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def check_contract(session, width=BRIDGE_FEATURES):
    """Mirror WindowedOnnxInferencer.loadModel() checks. Returns (T, report lines)."""
    ins, outs = session.get_inputs(), session.get_outputs()
    lines = []
    for kind, values in (("input", ins), ("output", outs)):
        for v in values:
            lines.append(f"  {kind:6s} name={v.name!r} shape={v.shape} type={v.type}")
    problems = []
    if len(ins) != 1 or len(outs) != 1:
        problems.append("must have exactly one input and one output")
    else:
        i, o = ins[0], outs[0]
        for v in (i, o):
            if v.type != "tensor(float)":
                problems.append(f"{v.name} must be float32")
            if not (v.shape[0] == 1 or isinstance(v.shape[0], str)):
                problems.append(f"{v.name} batch dim must be 1 or symbolic")
        if len(i.shape) != 3 or i.shape[2] != width or not isinstance(i.shape[1], int):
            problems.append(f"input must be [1, T(fixed), {width}]")
        if len(o.shape) != 2 or o.shape[1] != BRIDGE_OUTPUTS:
            problems.append(f"output must be [1, {BRIDGE_OUTPUTS}]")
    if problems:
        raise SystemExit("BRIDGE contract FAILED:\n  " + "\n  ".join(problems) + "\n" + "\n".join(lines))
    return ins[0].shape[1], lines


def main(argv=None):
    # Read the command-line options. The run can be a training directory or the saved model itself.
    args = parse_args(argv)
    import keras
    import onnxruntime as ort

    # The Keras file holds the decoder weights. Its training config identifies the input
    # columns and the movements being predicted. Give both export files the same stem
    # so BRIDGE can find the companion JSON when it loads the ONNX model.
    model_path, config = resolve_run(args.run)
    out_path = Path(args.out) if args.out else model_path.with_name("model.onnx")
    manifest_path = out_path.with_name(out_path.stem + ".bridge.json")

    # Each output column represents one degree of freedom (DOF). Start with the names in
    # training order. Extra names from the command line label constant-zero outputs
    # that will follow the learned outputs in each prediction.
    names = config.get("data", {}).get("dof_names")
    append_zero_thumbint = config.get("bridge_export", {}).get("append_zero_thumbint") is True
    zero_names = args.append_zero_dofs or []
    # Some five-output training configs already request a zero for thumbint. Honor that
    # setting and check whether the command line requests a conflicting set of outputs.
    if append_zero_thumbint:
        if zero_names and zero_names != ["thumbint"]:
            sys.exit("--append-zero-dofs conflicts with bridge_export.append_zero_thumbint.")
        if not isinstance(names, list) or len(names) != 5 or "thumbint" in names:
            sys.exit("A constant sixth thumbint requires five trained DOF names excluding thumbint.")
        zero_names = ["thumbint"]
    if isinstance(names, list) and names:
        names = names + zero_names
    # BRIDGE needs six slots. Each needs a distinct label so a prediction can be
    # associated with the intended movement.
    if not names or len(names) != BRIDGE_OUTPUTS or len(set(names)) != BRIDGE_OUTPUTS:
        sys.exit(f"Trained and appended DOF names together must be {BRIDGE_OUTPUTS} distinct names, got {names!r}")

    # Load the decoder for prediction using its saved weights.
    model = keras.saving.load_model(model_path, compile=False)
    # Translate the training columns into BRIDGE EMG IDs. For example, KDF column 192
    # is EMG feature 0 because the first 192 KDF columns are neural features.
    feature_ids = bridge_feature_ids(config, model.input_shape[-1])
    # The wrapper adapts the saved decoder to BRIDGE. For a three-finger decoder, it
    # can turn [thumb, index, middle] into [thumb, index, middle, 0, 0, 0]. In the
    # printed input shape, B counts windows. Each window contains a fixed number of
    # consecutive frames, and each frame contains one value per training feature.
    wrapper, window, trained_features = build_bridge_wrapper(model, feature_ids, len(zero_names))
    print(f"Trained model: input [B, {window}, {trained_features}] --> output [B, {model.output_shape[-1]}]")

    # Real recordings: confirm the zero-padding assumption and measure the frame interval.
    kdf_windows = []
    frame_ms = args.frame_interval_ms
    for kdf in args.check_kdf:
        nip, feats = read_five_section_kdf(kdf)
        # For a 720-input decoder the wrapper supplies zeros for the neural columns.
        # Check that these zeros reproduce what the decoder saw in this recording.
        if trained_features == KDF_FEATURES and np.any(feats[:, :NEURAL_FEATURES] != 0):
            sys.exit(f"{kdf}: neural columns 0..191 are not all zero; zero-padding would not "
                     "reproduce training. This exporter supports EMG-only (zero neural) KDFs.")
        if frame_ms is None:
            # Adjacent timestamps give frame spacing in hardware ticks. Take the median,
            # divide by ticks per second, then convert seconds to milliseconds. The first
            # recording supplies this value unless the caller specified an interval.
            frame_ms = float(np.median(np.diff(nip))) / NIP_HZ * 1000.0
        kdf_windows.append(feats)
    if frame_ms is None:
        # Use the default when neither a recording nor a timing override was supplied.
        frame_ms = 33.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Store the weights and normalization constants in the ONNX graph. The opset
    # selects the version of ONNX operations used to express the calculation.
    export_frozen_onnx(wrapper, window, out_path, args.opset)

    # Remove stored constants from the list of inputs that BRIDGE must supply.
    clean_onnx(out_path)

    # The companion JSON describes how BRIDGE should prepare incoming frames and
    # label predictions. For a selected-input model, featureIndices lists the
    # EMG channels in the exact order expected by the decoder.
    manifest = {
        "layout": LAYOUT if feature_ids is None else LAYOUT + "-selected",
        "inputScale": args.input_scale,
        "frameIntervalMs": round(frame_ms, 3),
        "outputNames": list(names),
    }
    if feature_ids is not None:
        manifest["featureIndices"] = feature_ids

    # Open the saved file in ONNX Runtime and check the interface BRIDGE expects:
    # one float32 window in, one row of six float32 predictions out.
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    _, lines = check_contract(session, wrapper.input_shape[-1])
    print("ONNX graph (BRIDGE contract OK):")
    print("\n".join(lines))

    # Use a fixed random seed so the same eight synthetic windows are checked on every
    # run, even without a recording. Array axes are [windows, frames, KDF columns].
    rng = np.random.default_rng(0)
    batches = [rng.normal(0, 1, (8, window, KDF_FEATURES)).astype(np.float32)]
    batches[0][:, :, :NEURAL_FEATURES] = 0
    for feats in kdf_windows:
        # Sample up to 64 complete windows spread across this recording. The last
        # valid starting frame is one window length before the end.
        starts = np.linspace(0, len(feats) - window, num=min(64, len(feats) - window + 1)).astype(int)
        batches.append(np.stack([feats[s:s + window] for s in starts]))
    worst = 0.0
    in_name, out_name = session.get_inputs()[0].name, session.get_outputs()[0].name
    # Keras and ONNX Runtime can round intermediate calculations differently.
    # For each learned output, allow an absolute difference of atol plus rtol
    # times the magnitude of its Keras reference. The absolute term covers values near zero.
    atol, rtol = 5e-4, 1e-2
    for x in batches:
        # Recreate the BRIDGE input by taking the EMG columns and, when needed,
        # selecting channels in training order.
        emg = x[:, :, NEURAL_FEATURES:]
        if feature_ids is not None:
            emg = emg[:, :, feature_ids]
        # Use the original Keras prediction as the reference. A legacy 720-input model
        # gets the full KDF window. An EMG-input model gets the matching EMG columns.
        ref = model.predict(x if trained_features == KDF_FEATURES else emg, verbose=0)
        # Run ONNX one window at a time, as BRIDGE does. w[None] adds the size-one
        # batch dimension. Concatenate the rows to match the order of the Keras results.
        got = np.concatenate([session.run([out_name], {in_name: w[None]})[0] for w in emg])
        # Check appended outputs for exact zeros, then remove those columns from the
        # comparison array. Keras only provides reference values for learned outputs.
        if zero_names:
            np.testing.assert_array_equal(got[:, -len(zero_names):], 0.0)
            got = got[:, :-len(zero_names)]
        np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol)
        worst = max(worst, float(np.max(np.abs(got - ref))))
    n_windows = sum(len(b) for b in batches)
    print(f"Parity ONNX vs Keras on {n_windows} windows: max |diff| = {worst:.2e} (atol {atol}, rtol {rtol}) OK")
    # Write the companion file after the shape and numerical checks pass.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(f"Wrote {manifest_path}: {json.dumps(manifest)}")
    return 0


# Start the export when this file is run directly. Importing it only defines the helpers.
if __name__ == "__main__":
    raise SystemExit(main())
