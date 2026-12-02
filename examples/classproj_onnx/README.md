# Train a decoder on class-project KDFs and load it in BRIDGE as ONNX

What this folder does: train a CLSTM decoder on FeedbackDecode KDFs with `unrbl_ml_pipeline`,
convert the trained `.keras` model to a `.onnx` that BRIDGE's **Windowed EMG neural network (ONNX)**
inferencer accepts, and confirm the input and output shapes.

| File | Purpose |
|---|---|
| `export_bridge_onnx.py` | `.keras` --> `model.onnx` + `model.bridge.json`, then checks the BRIDGE contract and ONNX vs Keras parity |
| `inspect_model.py` | Prints input/output names, shapes and dtypes of any `.onnx` or `.keras`; reports the BRIDGE contract |

Tested 2026-12-02 on the `classproj` sample data (LF, NO, PV) with Python 3.12, TensorFlow 2.22,
Keras 3.15, tf2onnx 1.17, onnx 1.23, onnxruntime 1.32.

---

## Quick version

From the repo root, on branch `dev-modeltesting-mamba-addition`, inside the venv:

```powershell
unrbl-train --config LeonardoProjectCNNconfig.json
python examples/classproj_onnx/export_bridge_onnx.py outputs\<run_dir> --check-kdf data\classproj\LF\TrainingData_20261109-122702_123447.kdf
python examples/classproj_onnx/inspect_model.py outputs\<run_dir>\model.onnx
```

Then in BRIDGE: Inference Designer --> **Windowed EMG neural network (ONNX)** --> pick `model.onnx`.

---

## 1. Get the right branch

The KDF training code (`unrbl-train`, `load_kdf`, the model registry) only exists on
`dev-modeltesting-mamba-addition`. `dev` and `main` do not have it.

```powershell
cd C:\Users\Leonardo\Documents\ResearchCode\unrbl_ml_pipeline
git fetch origin dev-modeltesting-mamba-addition
git checkout dev-modeltesting-mamba-addition
```

## 2. Create the environment (Python 3.11 to 3.13, not 3.14)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .
pip install tf2onnx onnx onnxruntime
```

macOS/Linux: `python3.12 -m venv .venv && source .venv/bin/activate`, then the same two `pip` lines.

## 3. Lay out the data and config

```
unrbl_ml_pipeline/
  LeonardoProjectCNNconfig.json      <-- your config, at the repo root
  data/
    classproj/
      LF/  TrainingData_*.kdf (+ .kef, BaselineData, TaskData, ...)
      NO/  ...
      PV/  20261109-120101/TrainingData_*.kdf   (nested session folders are fine)
```

**Paths inside the config are resolved relative to the config file**, not your shell directory.
With the config at the repo root, `"base_dir": "data/classproj/LF"` points at
`<repo>/data/classproj/LF`. If you move the config, fix `base_dir` or pass `--data-dir`.

What your config's data settings do, and why they are required for these files:

| Key | Value | Why |
|---|---|---|
| `kdf_glob` | `**/TrainingData_*.kdf` | Only TrainingData files have labelled kinematics. BaselineData (rest) and TaskData (online decoding) are excluded. |
| `kdf_format` | `five_section` | These KDFs have the 5-value header `[1, 720, 12, 12, 12]`. The loader default is `cob` (3-value header) and rejects them. |
| `num_raw_features` | `720` | 192 neural (all exactly 0 in these files) + 528 EMG. |
| `kinematic_column_indices` | `[0..5]` | BRIDGE requires **exactly 6 outputs**. Columns 0 to 4 are thumb, index, middle, ring, little. Column 5 is constant 0 in the LF data. |
| `dof_names` | 6 distinct names | Copied into `model.bridge.json` as `outputNames`. BRIDGE's TASKA driver drives fingers from the names `thumb`, `index`, `middle`, `ring`, `little`. Any other name (your `thumbint`) is ignored for the hand. |

## 4. Train

Smoke test first (one epoch, under a minute on CPU):

```powershell
unrbl-train --config LeonardoProjectCNNconfig.json --epochs 1
```

Full run (model default: up to 200 epochs with early stopping):

```powershell
unrbl-train --config LeonardoProjectCNNconfig.json
```

Expected output for the LF data:

```
=== [1/10] Loading .kdf files ===
  Matched 3 recordings; loaded 3.
=== [2/10] Splitting recordings (method=split_by_file) ===
  Split segments: train=1 val=1 test=1
=== [5/10] Building windows (window_size=10) ===
  Windows: train=(5047, 10, 720) val=(5031, 10, 720) test=(4983, 10, 720)
...
Run saved to: ...\outputs\clstm_decoder_feedbackdecode_target_touching_<timestamp>_<id>
```

The run folder holds `model.keras`, `config.json`, `metrics.json`, `performance.md` and plots.
`preprocessing.json` records the lag chosen by `align_lag` (for example `"lag": -7`, about
230 ms of EMG trailing the cue).

Useful flags: `--epochs N`, `--data-dir PATH`, `--kdf-glob "PV/**/TrainingData_*.kdf"`,
`--output-dir PATH`, `--list-models`, `--list-steps`.

## 5. Export to ONNX for BRIDGE

```powershell
python examples/classproj_onnx/export_bridge_onnx.py outputs\<run_dir> `
    --check-kdf data\classproj\LF\TrainingData_20261109-122702_123447.kdf
```

This writes two files into the run folder. **Keep them together; BRIDGE loads both.**

- `model.onnx`
- `model.bridge.json`, for example:
  ```json
  {"layout": "feedbackdecode-528", "inputScale": 0.2, "frameIntervalMs": 33.0,
   "outputNames": ["thumb", "index", "middle", "ring", "little", "thumbint"]}
  ```

Expected console output:

```
Trained model: input [B, 10, 720] --> output [B, 6]
ONNX graph (BRIDGE contract OK):
  input  name='emg_features' shape=['batch', 10, 528] type=tensor(float)
  output name='kinematics' shape=['batch', 6] type=tensor(float)
Parity ONNX vs Keras on 72 windows: max |diff| = 5.51e-07 (atol 1e-5, rtol 1e-4) OK
```

What the script does, in order:

1. Loads `model.keras` and the run's `config.json` (for `dof_names`).
2. Wraps the model: BRIDGE input `[batch, T, 528]` --> 192 zeros prepended --> trained `[batch, T, 720]`
   model --> `[batch, 6]`. This matches training exactly because the 192 neural columns are always 0.
   With `--check-kdf`, the script **refuses to export** if a KDF has non-zero neural columns.
3. Converts through a frozen `tf.function` with tf2onnx (opset 17), then binds the
   Normalization mean/variance as constants (see Troubleshooting).
4. Opens the ONNX in onnxruntime and applies the same checks BRIDGE's `WindowedOnnxInferencer`
   applies when it loads a model.
5. Compares ONNX against Keras on random windows and on real windows from each `--check-kdf`,
   using the tolerance in BRIDGE's plan (absolute 1e-5, relative 1e-4).

Options: `--out PATH.onnx`, `--input-scale 0.2`, `--frame-interval-ms 33`
(default: measured from the first `--check-kdf`, else 33), `--opset 17`.

## 6. Confirm input and output shapes

```powershell
python examples/classproj_onnx/inspect_model.py outputs\<run_dir>\model.onnx
python examples/classproj_onnx/inspect_model.py outputs\<run_dir>\model.keras
```

```
input   'emg_features'           shape=['batch', 10, 528] type=tensor(float)
output  'kinematics'             shape=['batch', 6] type=tensor(float)
dummy run: input [1, 10, 528] --> output [1, 6]
BRIDGE windowed ONNX contract: OK
model.bridge.json: {"layout": "feedbackdecode-528", ...}

input   'features'               shape=(None, 10, 720) dtype=float32
output  'keras_tensor_15'        shape=(None, 6) dtype=float32
```

| Tensor | `.keras` (pipeline) | `.onnx` (BRIDGE) |
|---|---|---|
| Input | `[batch, 10, 720]` float32, raw KDF features | `[batch, 10, 528]` float32, raw FeedbackDecode EMG features in Ripple order |
| Output | `[batch, 6]` float32 | `[batch, 6]` float32, order = `outputNames` |
| Normalization | inside the graph | inside the graph (feed raw features, not z-scored) |
| Postprocessing (deadband, latching) | applied by the pipeline's evaluation code | **not in the graph** |

`10` is `model.window_size`, about 330 ms at one frame per 33 ms.

## 7. Load in BRIDGE

1. Inference Designer --> add **Windowed EMG neural network (ONNX)**.
2. Pick `model.onnx`. BRIDGE reads `model.bridge.json` from the same folder automatically.
3. Wire a Ripple source streaming `feedbackdecode-528` features at input scale 0.2.

BRIDGE enforces at runtime:

- The stream's `inputScale` must equal the manifest's (0.2), otherwise the node errors with
  "Ripple input scale ... differs from the trained scale ...".
- A gap longer than 1.5 x `frameIntervalMs` (about 50 ms) between frames resets the window, and no
  prediction comes out until 10 new frames have arrived.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Invalid or ambiguous KDF layout` or `payload size ... not a multiple of row count` | `kdf_format` missing or `cob`. Use `"five_section"`. |
| `Expected 496 features, found 720` | Old `num_raw_features`. Set `720`. |
| `No .kdf files matched pattern` | `base_dir` resolved relative to the config file's location. Check where the config lives, or pass `--data-dir`. |
| `Need at least 3 kdf files` | `split_by_file` needs 3 or more recordings after filtering. |
| Export: `Model outputs N values; BRIDGE requires 6` | Set exactly 6 `kinematic_column_indices` and 6 `dof_names`, retrain. |
| Export: `neural columns 0..191 are not all zero` | That recording has neural data, so feeding zeros for those columns would not reproduce training. This script only supports EMG-only (zero neural) KDFs. |
| BRIDGE: `Expected one float32 input [1, T, 528] ...` | Check the file with `inspect_model.py`. |
| `unrbl-train` not found | venv not activated, or `pip install -e .` was run on a branch without `cli.py`. |

Why the export does not use `model.export(format="onnx")`: with Keras 3.15 / tf2onnx 1.17 the
frozen Normalization mean and variance come out as two extra, unfed graph inputs
(`.../feature_normalization_1/Sub/y:0`, `.../Sqrt/x:0`). BRIDGE rejects graphs with more than
one input. The script binds those captured tensors as initializers, and the parity check
confirms the result matches Keras.

## Notes on the current config

- `base_dir: data/classproj/LF` trains a single-subject model. With 3 recordings, `split_by_file`
  leaves **one file each** for train, val and test (about 170 s of training data). Per-subject
  training is the right choice for surface EMG, since electrode placement differs between people.
  To use more of LF's data while keeping a held-out test, consider a within-file split
  (`split_by_file_chunks` or `split_by_detected_trial`). Note that these let train and test
  share a recording session.
- Column 5 (`thumbint`) is constant 0 in the LF files, so that output learns a constant and its
  R2/correlation are reported as `N/A`.
- `align_lag` only shifts training targets. The exported model is still causal: it sees the last
  10 frames and nothing ahead, so BRIDGE needs no lag setting.
