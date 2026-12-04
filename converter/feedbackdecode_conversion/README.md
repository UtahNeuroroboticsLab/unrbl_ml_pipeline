# feedbackdecode_conversion

Tools for bringing decoders trained in the lab's FeedbackDecode system into BRIDGE.
Created by Leonardo M. Ferrisi.

## kalman_filter_converter.py

Setup, required packages and every argument: see `KALMAN_FILTER_CONVERTER_README.md`.

Converts a trained FeedbackDecode Kalman filter into one `<name>.json` holding the
filter matrices plus a readable list of every input feature and output state.

The trained filter is the `.mat` FeedbackDecode saves next to the training `.kdf`,
named `TrainingData_<session>_<start>_<end>.mat`. The `.kdf` holds the features
the filter was trained on, not the filter itself.

```
pip install numpy scipy
python kalman_filter_converter.py path/to/TrainingData_20261109-122702_123447_123759.mat ^
    --training-set path/to/training_set ^
    --kdf path/to/TrainingData_20261109-122702_123447.kdf
```

`--training-set` names the movements (otherwise `DOF1`, `DOF2`, ...). `--kdf`
confirms that `KalmanIdxs` selects the exact training features from the KDF.
`--out` sets the output path stem (default: next to the `.mat`).
`--fixture <path>` also writes a BRIDGE test fixture: the model plus the first
200 training frames and the Python fixed-gain states, used by
`src/tests/feedbackDecodeKalmanModel.test.ts` to check the TypeScript filter
matches Python. The current fixture is `src/tests/fixtures/feedbackdecode_kalman_lf.json`.

### What is in the .json

| Key | Shape | Meaning |
| --- | --- | --- |
| `parameters.A` | 6 x 6 | State transition |
| `parameters.W` | 6 x 6 | State noise covariance |
| `parameters.H` | 48 x 6 | Observation model (FeedbackDecode name; BRIDGE calls this `C`) |
| `parameters.Q` | 48 x 48 | Observation noise covariance |
| `parameters.K` | 6 x 48 | Steady-state gain, precomputed for BRIDGE's fixed-gain `PositionKalman` |
| `parameters.x0` | 6 | Initial state: movements at 0, bias at 1 |
| `kalman_indices_1based` | 48 | Columns of the 720-long KDF feature vector, in input order |
| `movement_dofs_1based` | 5 | Which of FeedbackDecode's 12 DOFs each movement state is |
| `gain`, `threshold` | 5 x 2 | FeedbackDecode post-processing per movement; column 1 flexion, column 2 extension |
| `baseline` | 720 | FeedbackDecode feature baseline, subtracted from finished features |
| `inputs`, `outputs` | | Readable description of each input feature and output state |
| `feedbackdecode_settings`, `validation`, `kdf_check` | | Source settings and conversion checks |

Shapes are for the 2026-11-09 decoders; the script reads them from the file.

### Inputs and outputs

Inputs: 48 features selected from FeedbackDecode's 720-long feature vector
(192 neural slots, unused here, then 528 EMG features). Outputs: 5 movement
states (thumb, index, middle, ring, little in the current `training_set`) plus
one constant bias state. The bias state must start at 1: starting it at 0 shifts
the resting thumb estimate from 0.04 to 0.37 on this decoder.

### How FeedbackDecode builds the 528 EMG features

From `FeedbackDecode.m` and `dependencies/genEMGMatrix.m`:

1. Acquisition: Ripple port-C LFP stream at 1 kHz, NIP filters set to LFP
   filter 4 (EMG bandpass, labeled 15-350 Hz in the source) and notch filter 3.
   Values are scaled by 0.2 to microvolts. BRIDGE's Python streamer already uses
   the same stream and filters, and XippPy returns microvolts directly.
2. Layout: 8 leads of 4 channels. Features 1-80 are 10 per lead: the 4
   single-ended channels, then differentials 12, 13, 14, 23, 24, 34. Features
   81-528 are every cross-lead pair (a, b), a < b, in `nchoosek(1:32, 2)` order.
   A differential is a minus b.
3. Feature value: `mean(abs(x))` over `KernelWidth` (0.3 s = 300 samples),
   recomputed every `BaseLoopTime` (33 ms). A `Log10` option exists but this
   decoder's setting is not stored in the `.mat`.
4. Baseline: when `ApplyBaseline` is 1, `BaselineData` is subtracted from the
   finished features. BRIDGE instead subtracts a raw-channel baseline before
   rectification (decision D9). These are not equivalent.

Channel mapping: FeedbackDecode reorders channels with the lab function `p2a`
(passive-to-active) only when the map is `pNeural/aEMG` or `aNeural/aEMG`.
The lab uses passive EMG electrodes, so no reordering applies and channel
numbers are the sleeve's passive order.

### How the 48 features were chosen

`FeedbackDecode.m` sends `AutoPopGram` to `FeedbackDecodeAux.m`, which:

1. Parses the training KEF/KDF and finds one global lag in -20 to 20 frames that
   maximizes mean absolute feature-kinematic correlation
   (`autoSelectMvntsChsCorr_FD.m`). Features are circularly shifted by it.
2. Pre-screens candidates: any feature with absolute correlation of at least 0.3
   to any movement direction (`corrChanSelZeroMeanDarpa.m`, window `all`).
3. Runs forward selection with Gram-Schmidt orthogonalization
   (`gramSchmDarpa.m`, all movements jointly, no stopping criterion): pick the
   candidate most correlated with the current residual, project it out of the
   residual and out of every other candidate, renormalize, repeat until 48.
4. Removes user-marked bad indices after selection, so fewer than 48 can remain.
5. Splits the result into `KalmanEMG` (features 1-80) and `KEMGExtra` (81-528).

### Validation

Confirmed against `LF` session data on 2026-11-20:

- KDF layout: 5 x float32 header `[version, nFeatures, nKinematics, nTargets, nKalman]`,
  then float32 rows `[timestamp, 720 features, 12 kinematics, 12 targets, 12 Kalman]`.
  Timestamps are 30 kHz NIP ticks.
- `subZ` in the `.mat` equals the KDF features at `KalmanIdxs` exactly.
- The 528 layout holds on recorded data: after adding the baseline back, every
  differential feature d(a,b) in two LF training KDFs (122836 and 123447, about
  5,000 frames each) lies between |MAV(a) - MAV(b)| and MAV(a) + MAV(b), with zero
  violations out of about 2.5 million checks each. The naive layout (32
  single-ended first, then all pairs) violates this bound in 38% of checks.
- KDF features are stored with the baseline already subtracted (values go
  negative). The `.mat` `BaselineData` equals the mean of the session's
  `BaselineData_*.kdf` exactly, so the converter's `baseline` is the right value
  to subtract live.
- Replaying `subZ` through the converted filter tracks `subX` at r = 0.81 to 0.90
  (in-sample, so optimistic). Steady-state and time-varying gain agree.

TODO: Add a BRIDGE `PositionArtifact` JSON export once BRIDGE has a
`feedbackdecode-528` feature type matching the layout above.

### Changelog

**2026-11-25: Standard decoders, the in-filter state clip, panel settings and live parity (converter 1.3, output format 3)**

- **Kalman types.** FeedbackDecode saves a `KalmanType` with each decoder. The
  converter handles `Mean` (trained movements plus a constant bias state,
  `kalman_test_bias`) and `Standard` (one state per DOF, no bias, `kalman_test`),
  and refuses other types by name. A Standard decoder keeps a state for all 12
  DOFs; `active_dofs_1based` lists the ones whose training kinematics vary, and
  only those are published in BRIDGE.
- **In-filter state clip.** FeedbackDecode clips each movement state to
  `[-1/gain_extension, 1/gain_flexion]` every frame (gain 0 = unbounded); the
  clipped state is what the next frame starts from. BRIDGE did not, so its state
  could run far past 1 (4.55 on the LF session) and the hand stayed closed long
  after relaxing. Both the converter's Python filter and BRIDGE now clip.
- **Live parity (`--task-kdf`).** Training `.kdf` files hold no decoder output
  (Kalman columns all 0). `TaskData_<session>.kdf` does, and
  `EventParams_<session>.txt` logs each `ApplyTraining` (its training `.kdf` and
  features), which gives the decode window. LF 2026-11-09, BRIDGE vs
  FeedbackDecode live, 11,347 frames: with the clip, 98.7% of frames match within
  1e-5 on all five DOFs at once (r = 1.0 per DOF); without it, about 61%. The
  rest are the first 100 frames and frames just after logging gaps. Fixed and
  time-varying gain agree once the clip is in, so BRIDGE keeps the fixed gain.
  EventParams numbers features 8 higher than the `.mat`, so the window is matched
  on the training `.kdf` name and the feature spacing.
- **Panel settings (`--ss-struct`).** `SSStruct_<session>.mat` saves CtrlMode,
  LimitExt and DynFlag; earlier notes called these unsaved. The LF 2026-11-09
  session ran with LimitExt = 0 (BRIDGE had assumed 1; no effect for that
  decoder, since its extension gain is 0).
- **Fixtures.** `feedbackdecode_kalman_lf.json` was regenerated with the clip
  (10 of its 200 frames reach it), and `feedbackdecode_kalman_standard.json` was
  added (Standard, 2 trained DOFs, 88 frames at the clip).
- **Tests.** `feedbackdecode_conversion/tests/test_kalman_filter_converter.py`
  covers types, the clip, active DOFs, panel settings, the decode window and the
  post-processing used for parity, with no lab data needed.

**2026-11-20: `--fixture <path>` (converter version 1.2, output format 2)**

Passing `--fixture <path>` also writes a test fixture for BRIDGE, for example:

```
python kalman_filter_converter.py <decoder>.mat --fixture ../src/tests/fixtures/feedbackdecode_kalman_lf.json
```

A fixture is a small saved file of inputs plus their known-correct outputs, so a
test can check code against it. This one holds:

- `model`: the converted decoder (same content as the normal `.json` output).
- `observations`: the first 200 training frames of the decoder's 48 selected
  features (`subZ` from the `.mat`, already baseline-subtracted).
- `expected_states`: the Python fixed-gain filter's output for each frame (5
  movements plus the bias state).

`src/tests/feedbackDecodeKalmanModel.test.ts` runs BRIDGE's TypeScript filter
on `observations` and requires it to reproduce `expected_states`. Vitest cannot
read a `.mat` or run Python, so the Python answers are computed once and saved.
Fixed-gain is used because it is the same recursion BRIDGE's `PositionKalman`
runs.

The filter is deterministic, so the same inputs always give the same outputs.
The only difference between Python and TypeScript is floating-point rounding
(about 2e-14 on the LF decoder). The test tolerance of 1e-9 allows for that but
catches real mistakes (wrong matrix, transposed index, wrong initial state).
Session-to-session variance in live EMG is a separate question this test does
not cover.

How a fixture differs from a KDF:

| | KDF | Fixture |
| --- | --- | --- |
| What it is | A FeedbackDecode recording of a session | A small test file in the BRIDGE repo |
| Contents | Every frame: timestamp, all 720 features, 12 kinematics, 12 targets, 12 Kalman outputs | The model, 200 frames of the 48 selected features, and the expected filter outputs |
| Purpose | Data: train a decoder, analyze a session | Check code: does BRIDGE produce the same answer? |
| Changes | A new one every session | Fixed; regenerate only if the converter or the model changes |

A KDF records what happened. A fixture states what the code must output for
given inputs, so a test can pass or fail. The LF fixture's frames came from a KDF
(via the `.mat`'s `subZ`).

Also in this version: output is a single JSON file (replacing `.npz` plus
`_io.json`), and scipy is imported only when a `.mat` is loaded, so the layout
and KDF helpers work with numpy alone.

## gram_schmidt_selector.py

Runs FeedbackDecode's `AutoPopGram` feature selection in Python, steps 1 to 4
above, on a training `.kdf` and its `.kef`. It ports `parseTrainingData_RandTrials.m`,
`autoSelectMvntsChsCorr_FD.m`, `corrChanSelZeroMeanDarpa.m` and `gramSchmDarpa.m`
line for line, including two MATLAB details that change the answer: the `.kef` is
split on `\r\n` only, and the last kept training frame is dropped.

```
.venv\Scripts\python gram_schmidt_selector.py path\to\TrainingData_20261125-115236_115722.kdf ^
    --fraction 0.0667 ^
    --bad-idxs 1,16,28 ^
    --check-mat path\to\TrainingData_20261125-115236_115722_115936.mat
```

- `--fraction` (above 0, at most 1): select at most `floor(fraction x 720)`
  features. Omit it for FeedbackDecode's fixed 48 (about 0.0667). In
  FeedbackDecode the AutoThresh fraction only sets the count on the Stepwise
  path; the Gram-Schmidt path always uses 48, so a fraction is a BRIDGE option.
- `--bad-idxs`: 1-based indices into the 720 features, removed after selection
  (as `BadKalmanIdxs`), so fewer than the limit can remain.
- `--kef`: defaults to the `.kdf` name with `.kef`.
- `--check-mat`: compares the selection with a FeedbackDecode decoder's
  `KalmanIdxs` and `Lag` and records the result in the output.
- `--out`: output path (default `<kdf stem>_gram_schmidt.json`).

The output JSON holds the selection as 0-based indices into BRIDGE's 528 EMG
features (`emg_feature_indices_0based`, ascending), the pick order, the lag,
a readable description of each feature, and the same values in FeedbackDecode
panel numbering (`feedbackdecode_panel`: `KalmanEMG`, `KEMGExtra` as EMG
feature + 200, `KalmanMvnts`, `KalmanGain`, `Lag`). The panel numbering is why
EventParams logs show feature numbers 8 higher than the `.mat`.

Validation: identical `KalmanIdxs` and `Lag` on four FeedbackDecode decoders
(20261125-115236_115722, lag -2; LF 20261109-122702_123447, lag -11; PV 120917,
lag -4; PV 121722, lag -5). Unit tests on synthetic data:
`python -m unittest tests.test_gram_schmidt_selector`.

