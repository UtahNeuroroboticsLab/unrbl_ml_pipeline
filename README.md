# unrbl_ml_pipeline
A standardized python package for training ML models, replicating results, and studying Neurorobotics. This is tailor-made as a tool primarily for usage within the Utah Neurorobotics Lab, but is open-access for replicating results from prior publications as well.

## Installation

```bash
pip install unrbl-ml-pipeline
```

One command, everywhere. What you get is chosen by the interpreter you install into:

| Interpreter | Resolves to | Can do |
|---|---|---|
| Python 3.10–3.13 | numpy, TensorFlow, Keras, scikit-learn, matplotlib | everything: training, `.tflite` and `.keras` inference |
| Python 3.7 (Ripple Summit, i686) | numpy, `unrbl-tflite-runtime` 2.5.0 | `.tflite` inference only |

The distribution is `unrbl-ml-pipeline`; the import is `unrbl_ml_pipeline`.

<!-- There are no extras to remember - `[train]` and `[rppl]` do not exist. See
[Why markers](#why-markers) if you want the mechanism. -->

### Deploying to the Ripple Summit (Python 3.7, Debian 8, i686)

```bash
pip install unrbl-ml-pipeline
```

That is the whole install. The interpreter comes from
[`unrbl-tflite-runtime`](https://github.com/UtahNeuroroboticsLab/unrbl_tflite_runtime), the lab's
rebuild of TFLite 2.5.0 for i686/cp37, which is declared as an ordinary dependency and resolves
automatically on 3.7.

**Your pip must be >=19.3** to recognise the `manylinux2014` tag from an index - check with
`pip --version`. Older pip will not see the wheel and the install will fail to resolve.

> **TFLite compatibility ceiling.** The Summit's interpreter is **2.5.0 (2021)**. A model converted by
> a modern TF converter may use ops or a flatbuffer schema that 2.5.0 cannot load - and this fails
> **on-device after deploy**, not at conversion time. Validate converted models on the Summit (or
> against a 2.5.0 interpreter) before a run depends on them. There is no automated guard for this yet;
> add one to the export path when it is written.

### `.tflite` inference elsewhere

Nothing to install beyond the package. On 3.10+ TensorFlow is a dependency, so `tf.lite` is always
present - including on Windows and macOS, where no `tflite-runtime` wheel has ever existed.

`load_model()` tries `tflite_runtime` first and falls back to `tensorflow.lite`, so it uses whichever
backend your interpreter resolved to without a code change.

### `.keras` inference

Needs Python **>=3.11** (Keras 3), so **the Summit cannot load `.keras` at all** - the newest TF that
runs on 3.7 is 2.11, which predates the format. Convert to `.tflite` on a modern machine and deploy
that. `load_model()` checks the interpreter version and says so explicitly rather than failing with a
misleading "No module named keras".

### Why markers

The package supports everything, but the Summit's Python 3.7 cannot run most of it. That is expressed
with **environment markers** in `pyproject.toml`, not extras:

```toml
dependencies = [
    "numpy>=1.21",
    "tensorflow>=2.16;     python_version >= '3.10' and python_version < '3.14'",
    "scikit-learn;         python_version >= '3.10' and python_version < '3.14'",
    "matplotlib;           python_version >= '3.10' and python_version < '3.14'",
    "unrbl-tflite-runtime; python_version <  '3.8'",
]
```

<!-- An extra can only **add** to the core dependencies - there is no way to spell "core minus
TensorFlow" as an extra, so `[rppl]` could never have meant "the inference-only subset". A marker
whose condition is false drops its dependency silently, which is exactly the subtraction needed.
pip evaluates the condition against the interpreter it is installing into, so one command gives the
full stack on 3.11 and the 2.5.0 interpreter on 3.7. -->

The TF marker is **mandatory, not cosmetic**. TensorFlow declares `requires-python >=3.10`, so an
unmarked `tensorflow` in `dependencies` would fail the entire 3.7 resolve with "no matching
distribution" and take the Summit's install down with it.

The `< '3.14'` ceiling is **not** redundant with TF's own `requires-python`. TF declares `>=3.10` with
no upper bound, then ships no cp314 wheel - so without the ceiling, pip on 3.14 fails the *entire*
install rather than dropping TF. **Bump it when TF ships cp314.**

`requires-python` stays `>=3.7` and is load-bearing: raise it to 3.10 and pip refuses the package on
the Summit outright, making the 3.7 path impossible no matter what the markers say.

`numpy` deliberately has **no** marker - it declares its own `requires-python`, so pip resolves 1.21.6
on 3.7 and current numpy on 3.10+ by itself. Don't add one.

**Known gaps.** Both resolve to numpy only, with no interpreter, so `load_model()` raises:

| Interpreter | Why |
|---|---|
| Python 3.8/3.9 | TF needs >=3.10 and the i686 wheel is cp37-only - neither marker fires |
| Python 3.14+ | the ceiling above; TF has no cp314 wheel yet |

No lab machine runs either, and CI covers what actually ships (3.7 i686, 3.11–3.13). If one ever does,
those gaps need closing.

## Repository layout

```
src/unrbl_ml_pipeline/     # the package (src layout: it must be installed to import)
  __init__.py              # __version__ lives here - single source of truth
  inference.py             # load_model() - root module, must import on 3.7
  training/                # the 3.10+ subpackage; may import TF at module level
tests/                     # pytest; the whole suite must run on 3.7
  toy_model.tflite         # X -> 3X, one dense layer; the end-to-end inference fixture
pyproject.toml             # deps, markers, ruff config
.github/workflows/
  qa.yml                   # ruff + pytest on 3.11-3.13, plus a real i686 Python 3.7 job
  publish.yml              # on a v* tag: build + publish to PyPI via trusted publishing
```

Where new code goes:

| Adding | Goes in | Constraint |
|---|---|---|
| Inference, data reading, file formats | root modules | **must be 3.7-compatible** |
| Model definitions, training, plotting | `training/` | 3.10+ only; may use modern syntax |
| Anything importing `tensorflow` | never at import time from a root module | see below |

### The two rules that packaging imposes

Both survive the move to markers - the Summit now gets a *marker-thinned* install rather than a
core-only one, but it still has no TensorFlow and still runs Python 3.7.

1. **Root modules must stay Python 3.7-syntax-clean.** No `match`, no `X | Y` annotations, no dataclass
   `slots`. `ruff` is configured with `target-version = "py37"` and runs in CI, so this fails in review
   rather than on the lab machine. Use `from __future__ import annotations` if you want modern type
   syntax in annotations on 3.7.
2. **Never import `tensorflow` at package import time.** `import unrbl_ml_pipeline` must work on the
   Summit, where TF is absent. Import TF inside the functions/modules that need it, or put the module
   in `training/`. This matters *more* now that TF is a core dependency on 3.10+: there is no longer
   any dev environment where a stray root-level `import tensorflow` fails on its own, so
   `tests/test_core_import.py` and the 3.7 CI job are the only things that catch it.

## Contributing

```bash
git clone git@github.com:UtahNeuroroboticsLab/unrbl_ml_pipeline.git
cd unrbl_ml_pipeline
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                             # use Python 3.11-3.13; pulls TF
```

With [uv](https://docs.astral.sh/uv/), one command builds `.venv` (Python 3.12), installs the dev
tools plus `tensorflow[and-cuda]` (falling back to CPU TF if that fails), and runs a check that
imports everything and does a matmul on the GPU:

```bash
./scripts/setup_dev.sh
```

**Use 3.11–3.13, not 3.14.** TensorFlow has no cp314 wheel, so a 3.14 dev install resolves to numpy
only and `test_tflite_inference.py` skips - you would be running a suite that cannot exercise
`load_model()` at all.

Before opening a PR:

```bash
ruff check .
pytest
```

Both run in CI across 3.11/3.12/3.13. A separate job runs the built wheel on **real 32-bit i686
Python 3.7** and executes actual inference through it - that job is what holds the 3.7 support claim
honest. It cannot be done in a `python:3.7-slim` container: that image is x86_64, and the Summit's
interpreter wheel is i686-only, so it would not install there at all.

To check 3.7 locally before pushing (needs Docker):

```bash
python -m build --wheel
docker run --rm --platform linux/386 -v "$PWD:/io:ro" \
  quay.io/pypa/manylinux2014_i686@sha256:683a201f94d04ff9548ab51c9583b28a34a326a96363c3520260efdfdca3cc03 \
  sh -c 'PY=/opt/python/cp37-cp37m/bin/python
         mkdir -p /work && cp -r /io/tests /io/dist /work/ && cd /work
         $PY -m pip install dist/*.whl pytest && $PY -m pytest tests/ -v'
```

**Why it copies to `/work` instead of running in `/io`:** on Docker Desktop (Windows/macOS) the bind
mount is not a real Linux filesystem and `mmap` fails on it, so the TFLite interpreter dies with
`ValueError: Mmap of '11' failed` while loading the model - a mount artifact, not a bug in your
change. CI runs on a Linux runner where the mount is real, so `qa.yml` works straight out of `/io`.

That image digest is pinned deliberately - read the comment in `qa.yml` before changing it.

### Releasing

1. Bump `__version__` in `src/unrbl_ml_pipeline/__init__.py`.
2. Tag it: `git tag v0.1.0 && git push --tags`.

`publish.yml` builds and uploads to PyPI over OIDC trusted publishing. There is no API token to
rotate, and releases only happen from a tag on this repo.

## Intended Features

Here are the known features it needs, feel free to add:

- Plot Training
- Plot Testing
- read format @Fredi mentioned
- implement way to have y labeled different from what the actual output of the NN produces (y labeled is kinematics but maybe we also want confidence in real time) @Marshall Trout this might already be accessible after saving a Kera's/tflite model. Or it might be too advanced for our tflite that the Summit runs. Something to be aware of but I can chat with @Jewan Chae?
- additional preprocessing options for when using raw data (eventually neural :eyes:). Including preprocessing update rate and MAV window size.
- Additional postprocessing steps like kalman filters or latching filters in training and or testing.
- add in published models: 7 layer CNN, AlexNet, LSTM, C-LSTM,
- Provide wrapper to improve calling from command line
- Provide lean config files for simple use
- Provide code documentation
- provide how-to documentation for KDFs and other file types
- Improve inference pipeline so it is more simple
- provide example datasets for testing setup

Models:
1. George et al. EMBC 2018 (https://ieeexplore.ieee.org/document/8513342)
    - Thompson et. al. 2022

2. Thomson et al. LSTM (https://pmc.ncbi.nlm.nih.gov/articles/PMC12742979/) 
3. CLSTM by Troy (Recent)

----
Automated QA
- [x] `.github/workflows/qa.yml` - ruff + pytest on 3.11-3.13 and a real i686 Python 3.7 job
- [x] `.github/workflows/publish.yml` - tag-triggered PyPI release via trusted publishing

## TODOs:

- [ ] Add method for adding non-neural network model file like kalman filter
## Training on KDF recordings

The repository includes two runnable examples. Install the package into your Python
training environment first (`pip install -e .`), then run either example:

```bash
# Train and save a model, configuration, selection report, metrics, and plots.
python testfile.py --config config_train.jsonc

# Call train() directly and handle its return values yourself.
python testfile_train_api.py --config config_train.jsonc

# Override settings without editing the file.
python testfile.py --epochs 1 --beta 0.2 --date-from 2026-08-01 --date-to 2026-09-30
python testfile.py --kdf-glob 'hook*/*.kdf' --output-dir outputs/hook
python testfile_train_api.py --model caleb_decoder --epochs 1
python testfile.py --model kf_decoder
python testfile.py --list-models
python testfile.py --list-steps
```

Both examples work without arguments and locate their default `config_train.jsonc`
relative to the script. Importing either example does not start training. Edit `MODEL`,
`OVERRIDES`, and (in the direct example) `PREPROCESSING_STEPS` to configure runs in Python.
The installed `unrbl-train` command accepts the same flags; without a config it searches
`data/training_data` relative to the current working directory.

The default example trains a stateless CLSTM with 64 convolution filters, 128 LSTM units,
10-sample windows, and ordinary MSE. Both model-output and postprocessing deadbands are
disabled. Its trial splitting includes each movement's following rest period; this is
independent of output deadbanding. It uses up to 200 epochs with early stopping, so use
`--epochs 1` for a short check. Switching models preserves that model's architecture,
preprocessing, window size, and optimizer unless you override them explicitly.

KDF training keeps preprocessed arrays in CPU memory and transfers individual batches
to the model for training, validation, prediction, and evaluation. Only sample indices
are shuffled, with one batch prefetched. This avoids placing entire windowed splits on
the GPU; `--batch-size` controls the transfer size as well as the optimizer batch size.
The complete windowed dataset still needs to fit in system RAM.

Training prints numbered stage headings and a file-by-file quality readout, for example
`[KEEP   score=0.362] ... T=2453` or `[REJECT score=0.149 < 0.2] ...`. Date exclusions
and unreadable files print `[SKIP]` with the reason. Paths are relative to the data
directory so files in different movement folders are distinguishable. Stage counts
follow the chosen preprocessing steps and include saving and reporting when requested.
Pass `verbose=0` to `train()` or `run_training()` to silence these messages and epochs.

### Configuration and selection

Configuration precedence is model defaults, JSONC, Python overrides, then explicit CLI
arguments. `model_overrides` sections apply only to the named model, allowing one config
to hold CLSTM settings without applying them to Caleb or the Kalman estimator. Ordered
`preprocessing_steps` lists replace the model's list, rather than being appended to it.
These are package-native configs; TrueFaith configs are not automatically translated.

- `data.base_dir` and `data.kdf_glob` select recordings recursively. Patterns can restrict
  movement folders. Paths in JSONC are relative to that file; paths supplied directly in
  Python or on the command line are relative to the caller's working directory.
- `data.date_from` and `data.date_to` are optional inclusive `YYYY-MM-DD` bounds, based on
  the `trainKDF_YYYYMMDD-HHMMSS` filename segment, including filenames with prefixes.
  Files without valid timestamps are excluded only when a date bound is active.
- `data.beta_threshold` keeps scores greater than or equal to beta. The score is the mean,
  across selected target DOFs, of each DOF's best absolute feature correlation. Constant
  DOFs contribute zero. Filtering occurs before splitting; changing beta can change the
  test set, so metrics from different thresholds do not isolate a training improvement.
- `data.kinematic_column_indices` defaults in the example to columns 0 through 5, excluding
  the seventh reserved column. Change these and `dof_names` for another recording setup.
- `model.window_size` and `model.prediction_lag_samples` control causal windows, which stay
  within recording/trial segments. Normalization statistics use training data only and
  are saved in the model. Flat `window_size`, `prediction_lag_samples`, and `beta_threshold`
  aliases remain accepted; canonical nested keys win within a single override layer.

The reference trial split can place trials from the same recording day in multiple
partitions. Select `split_by_detected_trial_session` or `split_by_session` when the
experiment requires day-level separation.

### Package APIs

Use the reporting wrapper for a complete recorded run:

```python
from unrbl_ml_pipeline.training import run_training

model, results = run_training(
    "clstm_decoder",
    config_path="config_train.jsonc",
    config={"epochs": 10},
    data_dir="data/training_data",
    output_dir="outputs",
)
print(results["run_dir"])
print(results["metrics"]["aggregate"])
```

Use `train()` when your application controls saving and reporting:

```python
from pathlib import Path
from unrbl_ml_pipeline import models
from unrbl_ml_pipeline.training import train

Path("outputs/direct").mkdir(parents=True, exist_ok=True)
model, results = train(
    models.get("clstm_decoder"),  # A registered name string also works.
    data_dir="data/training_data",
    config_path="config_train.jsonc",
    config={"epochs": 10},
    save_path="outputs/direct/model.keras",
)
history = results["history"].history
print(results["test_loss"])
```

KDF calls return `(model, results)`. Results include resolved `config`, preprocessing
`state`, `Y_test`, `Y_pred`, `Y_pred_raw`, and `trial_id_test`. Neural models additionally
return Keras `history` and raw `test_loss`; estimators return `test_mse`. Existing array
calls such as `train("examplemodel", x, y)` still return `(model, history)`.

The wrapper creates a unique UTC-stamped directory for each run:

| Artifact | Contents |
|---|---|
| `model.keras` or `model.pkl` | Saved neural model or fitted estimator |
| `config.json`, `run.json` | Resolved settings and selected model |
| `selection.json` | Matched paths, dates, scores, exclusions, load errors, split membership |
| `splits.json` | Segment paths, trial IDs, sample counts, and available split metadata |
| `history.json`, `loss.png` | Neural training and validation history |
| `metrics.json` | Aggregate and per-DOF errors, R², correlation; also raw prediction metrics |
| `predictions.png` | Grayscale held-out targets/predictions with gaps at segment boundaries |
| `performance.md` | Readable data/split summary, metrics, model details, source ranges, and embedded plots |
| `predictions_scatter.png` | Predictions versus targets with a perfect-agreement reference line |
| `spotlight_metrics.json`, `spotlight_predictions.png` | One test recording's held-out segments, using the same output processing |

Prediction plots subsample long traces for readability; metrics use every test sample.
`performance.md` follows the TrueFaith readout and links to artifacts that exist in the
run directory. It distinguishes unique recordings from split segments, and the mean of
per-DOF RMSEs from overall RMSE. Undefined R² or correlation for constant signals is
`null` in JSON and `N/A` in the report. Mean correlation excludes undefined DOFs.
The spotlight selects the first test-recording path in sorted order and reuses its
held-out predictions; it does not run a separate whole-file evaluation. The report
path is returned as `results["performance_path"]`.
Estimator runs omit epoch history and loss curves. `testfile_train_api.py` saves only the
model and prints result summaries. It shows where to obtain the data for your own plots.
The wrapper records failures in `failure.json` and re-raises the error.

Load default neural models using `keras.saving.load_model(path)` or the package's
`load_model_file(path)`; no unsafe Lambda loading is needed. Kalman models use
`KalmanFilterDecoder.load(path)`. Stateful/chunk training and packed-target losses such
as recency-weighted MSE are rejected by this runner until their training plumbing is
implemented. TFLite export and cross-validation are separate workflows.

### Evaluate a saved model on a held-out KDF

`tools/eval_kdf_with_model.py` runs a trained decoder on one labelled `.kdf` recording
and reports regression metrics (MSE, RMSE, MAE, R2, correlation) against the KDF's stored
kinematics. The KDF must not have been used during training.

**What you need:** a saved model file and a held-out `.kdf`. Passing the training run's
`config.json` is recommended because it carries the kinematic columns, window size,
prediction lag, DOF names, and postprocessing used during training.

| Model format | What config provides | Without config |
|---|---|---|
| `.keras` | columns, lag, postprocessing (window size read from the model) | works, but assumes default columns and no postprocessing |
| `.tflite` | columns, window size, lag, postprocessing | must pass `--window-size` and `--kinematic-columns` manually |
| `.pkl` (Kalman) | columns, postprocessing (no windowing needed) | works with default columns |

#### Keras (most common case)

```bash
python tools/eval_kdf_with_model.py \
  outputs/20261031-120000/model.keras \
  data/held_out/new_recording.kdf \
  --config outputs/20261031-120000/config.json \
  --output outputs/evaluations/new_recording
```

#### TFLite (without a saved config)

```bash
python tools/eval_kdf_with_model.py decoder.tflite held_out.kdf \
  --window-size 10 --kinematic-columns 0,1,2,3,4,5
```

#### Kalman decoder

```bash
python tools/eval_kdf_with_model.py outputs/run/model.pkl held_out.kdf \
  --config outputs/run/config.json
```

#### Output

Metrics print to stdout as JSON. With `--output <prefix>`, the tool also writes
`<prefix>.metrics.json` and `<prefix>.predictions.npz` (containing `y_true` and
`y_pred` arrays at full precision).

#### From Python

```python
from tools.eval_kdf_with_model import evaluate

metrics, y_true, y_pred = evaluate(
    "outputs/20261031-120000/model.keras",
    "data/held_out/new_recording.kdf",
    kinematic_columns=[0, 1, 2, 3, 4, 5],
    dof_names=["thumb", "index", "middle", "ring", "pinky", "wrist"],
)
```

#### External models

Neural models trained by this pipeline embed normalization layers. If evaluating an
external `.keras` or `.tflite`, verify that input scaling, feature order, output units,
window size, and lag match the original training procedure. Use `--postprocess off` to
skip saved postprocessing and report raw decoder output.

## Mamba decoders

Five Keras Mamba-1 variants support carry/reset training, train-only lag and channel selection, regularized objectives, and epoch-boundary resume. See [the Mamba guide](docs/mamba.md) and [declared loss compatibility](docs/loss_compatibility.md).

For cluster setup and Slurm submission, see [2026-10-31 - CHPC Mamba training](docs/2026-10-31_chpc_mamba_training.md).

```bash
python testfile.py --model mamba_decoder --config config_mamba.jsonc
```

# TODO

- make intuitive ubuntu install script
- figure out why kf train does not produce performance file

## Preprocessing Steps

*standard steps*:

- "load_kdf",
- "quality_filter",
- "split_by_detected_trial_deadzone",
- "align_lag",
- "align_trials",
- "normalize",
- "window"

*also*:
- "select_features"
- "split_by_detected_trial_session"
- "split_by_detected_trial"
- "split_by_file_chuncks"
- "split_by_file"
- "split_by_session"
- "split_by_trial"
- "split_holdout_latest"
- "stateful_chunk"
- "trajectory_chunk"