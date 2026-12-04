# kalman_filter_converter.py

Converts a Kalman decoder trained in FeedbackDecode (a `.mat` file) into one
`.json` file that BRIDGE can load in the Inference Designer: "FBD Kalman Filter
(Mean)" for Mean decoders, "FBD Kalman Filter (Standard)" for Standard ones (the
FeedbackDecode panel's Kalman type). The JSON holds the filter matrices, the 48 input features,
the decoded movements and the rest baseline, plus a readable description of every
input and output. Created by Leonardo M. Ferrisi.

For background (feature layout, how FeedbackDecode chooses features, validation
results), see `README.md` in this folder.

## What you need

- **Python 3.9 or newer.**
- **numpy** and **scipy** (listed in `requirements.txt`). scipy is only used to
  read the `.mat` file.
- A FeedbackDecode **decoder `.mat`**. FeedbackDecode saves it next to the
  training data, named `TrainingData_<session>_<start>_<end>.mat` (for example
  `TrainingData_20261109-122702_123447_123759.mat`). The `.kdf` files are
  training data, not the decoder.
- Its Kalman type must be **Mean** or **Standard** (set on the FeedbackDecode
  panel when training). Other types (Refit, LinSVReg, DWPRR, ...) are refused
  with a message naming the type.

## Setup

Use a separate virtual environment for this tool. Avoid installing scipy into
the Ripple streamer's build Python (`.ripple-build\python312`): that environment
should only contain what the streamer needs.

Windows (PowerShell), from the `bridge-app` folder:

```
python -m venv .venv-tools
.\.venv-tools\Scripts\pip install -r .\feedbackdecode_conversion\requirements.txt
```

macOS or Linux, from the `bridge-app` folder:

```
python3 -m venv .venv-tools
./.venv-tools/bin/pip install -r feedbackdecode_conversion/requirements.txt
```

Check it worked:

```
.\.venv-tools\Scripts\python.exe .\feedbackdecode_conversion\kalman_filter_converter.py --help
```

## Arguments

| Argument | Required | What it is |
| --- | --- | --- |
| `mat` (first, no flag) | Yes | Path to the decoder `.mat`. |
| `--training-set <path>` | Recommended | FeedbackDecode's `training_set` file (no extension). Used only to name the movements (`th`, `ind`, `mid`, `ring`, `lit`); without it they are named `DOF1` to `DOF5`. Use the `training_set` from the same session as the decoder. |
| `--kdf <path>` | Recommended | The decoder's training `.kdf` (same session and start time as the `.mat`, for example `..._123447.kdf` for `..._123447_123759.mat`). Confirms that the decoder's training features are exactly the KDF's features at its 48 indices. |
| `--ss-struct <path>` | Recommended | `SSStruct_<session>.mat`, saved by FeedbackDecode next to the decoder. Copies the panel settings that shape post-processing (CtrlMode per DOF, LimitExt, DynFlag) into the JSON. Without it, Position mode, LimitExt on and DynFlag off are assumed and the JSON says so. Fails if a decoded DOF is not in Position mode or DynFlag is on. |
| `--task-kdf <path>` | Recommended | `TaskData_<session>.kdf`, the session's recording while decoders were running. Compares BRIDGE's filter and post-processing with FeedbackDecode's live output and prints how closely they match. Training `.kdf` files cannot be used for this: they are recorded before the decoder exists, so their Kalman columns are all 0. |
| `--event-params <path>` | No | `EventParams_<session>.txt`, used with `--task-kdf` to find when this decoder went live. Default: the one next to the `--task-kdf`. |
| `--decode-start <NIP ticks>` | No | When the decoder went live, if there is no EventParams file. |
| `--out <path stem>` | No | Where to write the JSON, without the extension. Default: next to the `.mat`, same name, `.json`. |
| `--fixture <path>` | No | Also write a BRIDGE test fixture (the model plus 200 training frames and the Python filter outputs). Only needed to update `src/tests/fixtures/feedbackdecode_kalman_lf.json` or `feedbackdecode_kalman_standard.json`. |

Every flag takes a value. Put quotes around any path with spaces (Box paths have
them: `11 Projects`).

## Examples

Recommended (Windows, from `bridge-app`, with the files in the TTT Box folder):

```
.\.venv-tools\Scripts\python.exe .\feedbackdecode_conversion\kalman_filter_converter.py `
  "C:\Users\Leonardo\Box\JAGLAB\Students\Grads\LMF\11 Projects\11.34 TaskaControlClassProject\FeedbackDecode\TTT\TrainedData\LF\TrainingData_20261109-122702_123447_123759.mat" `
  --training-set "C:\Users\Leonardo\Box\JAGLAB\Students\Grads\LMF\11 Projects\11.34 TaskaControlClassProject\FeedbackDecode\TTT\training_set" `
  --kdf "C:\Users\Leonardo\Box\JAGLAB\Students\Grads\LMF\11 Projects\11.34 TaskaControlClassProject\FeedbackDecode\TTT\TrainedData\LF\TrainingData_20261109-122702_123447.kdf"
```

(The backtick at the end of a line continues the command in PowerShell; you can
also put it all on one line.)

With the panel settings and the live check (PowerShell; `$lf` saves typing):

```
$lf = 'C:\Users\Leonardo\Box\JAGLAB\Students\Grads\LMF\11 Projects\11.34 TaskaControlClassProject\FeedbackDecode\TTT\TrainedData\LF'
.\.venv-tools\Scripts\python.exe .\feedbackdecode_conversion\kalman_filter_converter.py "$lf\<decoder>.mat" `
  --training-set "$lf\..\..\training_set" --ss-struct "$lf\SSStruct_<session>.mat" `
  --task-kdf "$lf\TaskData_<session>.kdf"
```

The live check prints, for example (LF, 2026-11-09):
`Live parity vs TaskData_20261109-122702.kdf (11347 frames, first 100 excluded): 98.7% of frames within 1e-5`.

Minimal (names default to `DOF1` to `DOF5`, no KDF check):

```
.\.venv-tools\Scripts\python.exe .\feedbackdecode_conversion\kalman_filter_converter.py "<path to decoder .mat>"
```

Regenerating the BRIDGE test fixture:

```
.\.venv-tools\Scripts\python.exe .\feedbackdecode_conversion\kalman_filter_converter.py "<LF decoder .mat>" `
  --training-set "<training_set>" --fixture .\src\tests\fixtures\feedbackdecode_kalman_lf.json
```

## What you get

- `<decoder name>.json` next to the `.mat` (or at `--out`). Load it in BRIDGE:
  Inference Designer, add "FBD Kalman Filter (Mean)" or "FBD Kalman Filter
  (Standard)" to match the summary's `Model: mean` or `Model: standard`, then
  choose this file. Adding the wrong one shows which to use instead.
- A printed summary:
  - every input in decoder order: its KDF index, EMG feature number, kind
    (single-ended, within-lead or cross-lead differential) and channels;
  - every output: name, FeedbackDecode DOF, gain, threshold and in-filter state
    bounds, whether it was trained (Standard decoders keep a state for all 12
    DOFs; only trained ones are published), plus a Mean decoder's bias state;
  - the panel settings and where they came from (`--ss-struct` or assumed);
  - in-sample tracking (r per movement) on the decoder's own training data
    (optimistic: held-out performance will be lower);
  - with `--kdf`: `KDF check: 50/50 sampled training frames found exactly`;
  - with `--task-kdf`: the fraction of frames matching FeedbackDecode's live
    output and r per DOF. Expect about 99% within 1e-5; the rest sit just after
    logging gaps.

## Troubleshooting

| Message | Cause and fix |
| --- | --- |
| `error: unrecognized arguments: ...` | A path was given without its flag. Only the `.mat` has no flag; put `--training-set` or `--kdf` before the others. |
| `No module named 'numpy'` or `'scipy'` | The Python you ran does not have the packages. Use the `.venv-tools` Python from Setup. |
| `... is a MATLAB v7.3 (HDF5) file` | Re-save it in MATLAB with `save(name, '-v7')`. FeedbackDecode normally saves an older format that works. |
| `... has no TRAIN struct` | The file is not a trained decoder (for example a settings `.mat`). Use the `TrainingData_<session>_<start>_<end>.mat`. |
| `... size does not match the header layout` | The `--kdf` file is not a FeedbackDecode KDF, or is truncated. |
| KDF check below 50/50 | The `--kdf` is not the decoder's training file. Match the session and start time in the names. |
| BRIDGE says the model uses neural features | The decoder was trained with Utah array (neural) inputs; BRIDGE only streams the 528 EMG features. |
| `KalmanType '...' is not supported` | Retrain with Mean or Standard selected on the FeedbackDecode panel. |
| `the Kalman columns are all 0 ... holds no decoder output` | The `--task-kdf` is a training `.kdf`. Use `TaskData_<session>.kdf`. |
| `no ApplyTraining event loads this decoder's 48 features` | The decoder was never applied in that session, or the EventParams file is from another session. Pass `--decode-start <NIP ticks>` if you know when it went live. |
| `DOF n uses CtrlMode '...'` / `DynFlag ... is on` | BRIDGE implements Position mode without dynamic thresholds only. |

## Version

Converter 1.3, output format 3 (adds `kalman_type`, `active_dofs_1based`,
per-state `state_bounds` and `feedbackdecode_panel`). BRIDGE's loader
(`src/training/feedbackDecodeKalmanModel.ts`) accepts formats 2 and 3; format 2
files load as Mean decoders with assumed panel settings.
