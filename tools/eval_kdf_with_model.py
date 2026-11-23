"""Evaluate a saved decoder on one labelled, held-out KDF recording.

Author: Leonardo M. Ferrisi
Date: 2026-11-16

Supported formats: .keras, .tflite, .pkl (KalmanFilterDecoder).
Pass the training run's config.json to carry forward columns, window size,
prediction lag, DOF names, and postprocessing.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from unrbl_ml_pipeline.inference import load_model_file
from unrbl_ml_pipeline.training.kalman import KalmanFilterDecoder
from unrbl_ml_pipeline.training.metrics import regression_metrics
from unrbl_ml_pipeline.training.postprocessing import apply_postprocessing
from unrbl_ml_pipeline.training.preprocessing.load_kdf import load_one_kdf
from unrbl_ml_pipeline.training.preprocessing.window import make_windows

NEURAL_SUFFIXES = (".keras", ".tflite")
# .pkl is expected to be a KalmanFilterDecoder, not an arbitrary pickle.
KALMAN_SUFFIX = ".pkl"


# ---------------------------------------------------------------------------
# CLI and configuration
# ---------------------------------------------------------------------------

def _parse_comma_list(value, cast=str):
    """Parse "0,1,2" into [0, 1, 2]. Returns None when value is None."""
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return [cast(item) for item in items]


def _load_config(path):
    """Load a saved run's JSON config, or return an empty dict."""
    if path is None:
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _build_parser():
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate a .keras, .tflite, or Kalman .pkl decoder on one KDF.",
    )
    parser.add_argument(
        "model",
        help="Saved .keras, .tflite, or KalmanFilterDecoder .pkl file",
    )
    parser.add_argument("kdf", help="Labelled held-out .kdf recording")
    parser.add_argument(
        "--config",
        help="Saved run config.json supplying columns, lag, names, and postprocessing",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        help="Causal neural input window; required for TFLite without config",
    )
    parser.add_argument(
        "--prediction-lag-samples",
        type=int,
        help="Neural target lag in samples",
    )
    parser.add_argument(
        "--kinematic-columns",
        help="Comma-separated KDF target columns, e.g. 0,1,2,3,4,5",
    )
    parser.add_argument(
        "--dof-names",
        help="Comma-separated output names used in the metrics report",
    )
    parser.add_argument(
        "--kdf-format",
        choices=("auto", "cob", "five_section"),
        help="KDF binary layout",
    )
    parser.add_argument(
        "--postprocess",
        choices=("config", "off"),
        default="config",
        help="Use postprocessing from config (default) or disable it",
    )
    parser.add_argument(
        "--output",
        help="Write metrics JSON and arrays NPZ using this path prefix",
    )
    return parser


def _resolve_settings(args, config):
    """Merge CLI flags over saved training config. CLI wins when provided."""
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    columns = _parse_comma_list(args.kinematic_columns, int)
    if columns is None:
        columns = data_cfg.get("kinematic_column_indices")

    dof_names = _parse_comma_list(args.dof_names)
    if dof_names is None:
        dof_names = data_cfg.get("dof_names")

    window_size = args.window_size
    if window_size is None:
        window_size = model_cfg.get("window_size")

    prediction_lag = args.prediction_lag_samples
    if prediction_lag is None:
        prediction_lag = model_cfg.get("prediction_lag_samples", 0)

    kdf_format = args.kdf_format or data_cfg.get("kdf_format", "auto")

    postprocessing = None
    if args.postprocess == "config":
        postprocessing = config.get("postprocessing")

    return {
        "kinematic_columns": columns,
        "window_size": window_size,
        "prediction_lag": prediction_lag,
        "dof_names": dof_names,
        "kdf_format": kdf_format,
        "postprocessing": postprocessing,
    }


# ---------------------------------------------------------------------------
# Keras helpers
# ---------------------------------------------------------------------------

def _get_keras_input_geometry(model):
    """Extract (window_size, feature_count) from a single-input Keras model."""
    input_shape = model.input_shape

    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError("Only single-input Keras models are supported")
        input_shape = input_shape[0]

    if len(input_shape) != 3:
        raise ValueError(
            "Keras model must accept [batch, window, features] input; "
            f"got {input_shape!r}",
        )

    if input_shape[1] is None or input_shape[2] is None:
        raise ValueError(
            "Keras model must have fixed window and feature dimensions",
        )

    return int(input_shape[1]), int(input_shape[2])


def _check_keras_windows_match_model(model, windows):
    """Raise if KDF windows don't match the Keras model's expected input."""
    expected_window, expected_features = _get_keras_input_geometry(model)
    expected = (expected_window, expected_features)
    actual = tuple(windows.shape[1:])
    if actual != expected:
        raise ValueError(
            f"Keras model expects [window, features] {expected!r}, "
            f"KDF provides {actual!r}",
        )


# ---------------------------------------------------------------------------
# TFLite helpers
# ---------------------------------------------------------------------------

def _get_tflite_io(interpreter):
    """Return the single input and output detail dicts from a TFLite graph."""
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Only single-input, single-output TFLite models are supported")
    return inputs[0], outputs[0]


def _quantize_input(values, detail):
    """Convert float windows to the TFLite input tensor's expected dtype."""
    scale, zero_point = detail.get("quantization", (0.0, 0))
    if not scale:
        return values.astype(detail["dtype"])

    # Clip before int conversion to avoid wrapping outside calibration range.
    limits = np.iinfo(detail["dtype"])
    quantized = np.round(values / scale + zero_point)
    return np.clip(quantized, limits.min, limits.max).astype(detail["dtype"])


def _dequantize_output(values, detail):
    """Convert an integer TFLite output back to float."""
    scale, zero_point = detail.get("quantization", (0.0, 0))
    if not scale:
        return values
    return (values.astype(np.float32) - zero_point) * scale


def _check_tflite_windows_match_model(input_detail, windows):
    """Raise if KDF windows don't match the TFLite model's expected input."""
    input_shape = tuple(int(v) for v in input_detail["shape"])
    if len(input_shape) != 3:
        raise ValueError(
            "TFLite model must accept [batch, window, features] input; "
            f"got {input_shape!r}",
        )

    expected = input_shape[1:]
    actual = tuple(windows.shape[1:])
    if expected != actual:
        raise ValueError(
            f"TFLite input expects window/features {expected!r}, "
            f"KDF windows are {actual!r}",
        )
    return input_shape


def _predict_tflite_batched(interpreter, input_detail, windows):
    """Run all windows at once when the TFLite graph supports dynamic batch."""
    interpreter.resize_tensor_input(input_detail["index"], windows.shape, strict=False)
    interpreter.allocate_tensors()
    # Resizing invalidates tensor details; re-fetch after allocate_tensors().
    input_detail, output_detail = _get_tflite_io(interpreter)

    interpreter.set_tensor(input_detail["index"], _quantize_input(windows, input_detail))
    interpreter.invoke()
    output = interpreter.get_tensor(output_detail["index"])
    return _dequantize_output(output, output_detail)


def _predict_tflite_sequential(interpreter, input_detail, output_detail, windows):
    """Run one window at a time for static-batch-1 TFLite graphs."""
    predictions = []
    for window in windows:
        single = window[None, ...]
        interpreter.set_tensor(
            input_detail["index"],
            _quantize_input(single, input_detail),
        )
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])
        predictions.append(_dequantize_output(output, output_detail)[0])
    return np.asarray(predictions)


def _predict_tflite(interpreter, windows):
    """Run TFLite inference, returning predictions shaped [samples, DOFs]."""
    input_detail, output_detail = _get_tflite_io(interpreter)
    input_shape = _check_tflite_windows_match_model(input_detail, windows)

    # shape_signature reveals truly dynamic axes; shape often shows batch=1
    # even when the graph can be resized.
    signature = input_detail.get("shape_signature", input_shape)
    batch_is_dynamic = int(signature[0]) == -1

    if batch_is_dynamic:
        prediction = _predict_tflite_batched(interpreter, input_detail, windows)
    elif input_shape[0] == 1:
        prediction = _predict_tflite_sequential(
            interpreter, input_detail, output_detail, windows,
        )
    else:
        raise ValueError(
            f"TFLite model has fixed batch size {input_shape[0]}; "
            "expected 1 or dynamic",
        )

    prediction = np.asarray(prediction)
    if prediction.ndim != 2:
        raise ValueError(
            "TFLite model output must be [samples, DOFs]; "
            f"got {prediction.shape!r}",
        )
    return prediction


# ---------------------------------------------------------------------------
# Prediction dispatch by model format
# ---------------------------------------------------------------------------

def _build_neural_windows(recording, window_size, prediction_lag):
    """Build causal windows and aligned targets using the training windower."""
    return make_windows(
        [recording],
        window_size,
        prediction_lag_samples=prediction_lag,
    )


def _predict_neural(model, suffix, recording, window_size, prediction_lag):
    """Run a Keras or TFLite model on windowed KDF features."""
    windows, y_true, trial_ids, _ = _build_neural_windows(
        recording, window_size, prediction_lag,
    )

    if suffix == ".keras":
        _check_keras_windows_match_model(model, windows)
        prediction = model.predict(windows, verbose=0)
    else:
        prediction = _predict_tflite(model, windows)

    return y_true, np.asarray(prediction), trial_ids


def _predict_kalman(model_path, recording):
    """Run a saved Kalman decoder on the full raw feature sequence."""
    model = KalmanFilterDecoder.load(model_path)

    expected_features = model.C.shape[0]
    actual_features = recording.features.shape[1]
    if actual_features != expected_features:
        raise ValueError(
            f"Kalman model expects {expected_features} features, "
            f"KDF provides {actual_features}",
        )

    y_true = recording.kinematics
    prediction = model.predict(recording.features)
    trial_ids = np.full(len(y_true), recording.trial_id)
    return y_true, prediction, trial_ids


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
    model_path,
    kdf_path,
    kinematic_columns=None,
    window_size=None,
    prediction_lag=0,
    dof_names=None,
    kdf_format="auto",
    postprocessing=None,
):
    """Evaluate a saved model against one held-out KDF recording.

    Returns (metrics, y_true, y_pred) in original kinematic units.
    Importable from notebooks without the CLI.
    """
    model_path = Path(model_path)
    suffix = model_path.suffix.lower()

    # Load KDF: features keep their on-disk order; only kinematics are column-selected.
    recording = load_one_kdf(
        str(kdf_path),
        kinematic_column_indices=kinematic_columns,
        kdf_format=kdf_format,
    )

    # --- Run inference by model format ---

    if suffix == KALMAN_SUFFIX:
        y_true, prediction, trial_ids = _predict_kalman(model_path, recording)

    elif suffix in NEURAL_SUFFIXES:
        model = load_model_file(model_path)

        # Keras embeds window geometry; TFLite does not, so require it externally.
        if window_size is None:
            if suffix == ".tflite":
                raise ValueError("--window-size is required for TFLite models")
            window_size, _ = _get_keras_input_geometry(model)

        y_true, prediction, trial_ids = _predict_neural(
            model, suffix, recording, int(window_size), int(prediction_lag),
        )

    else:
        raise ValueError(
            f"Unsupported model suffix {suffix!r}; "
            "expected .keras, .tflite, or .pkl",
        )

    # --- Validate shape and apply optional postprocessing ---

    if prediction.shape != y_true.shape:
        raise ValueError(
            f"Prediction shape {prediction.shape!r} does not match "
            f"KDF target shape {y_true.shape!r}",
        )

    if postprocessing:
        prediction = apply_postprocessing(prediction, trial_ids, postprocessing)

    metrics = regression_metrics(y_true, prediction, names=dof_names)
    return metrics, y_true, prediction


# ---------------------------------------------------------------------------
# Output and entry point
# ---------------------------------------------------------------------------

def _save_results(output_prefix, metrics, y_true, prediction):
    """Write metrics JSON and prediction arrays to disk."""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    with open(str(prefix) + ".metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    np.savez(
        str(prefix) + ".predictions.npz",
        y_true=y_true,
        y_pred=prediction,
    )


def main(argv=None):
    """CLI entry point. Returns a shell exit code."""
    args = _build_parser().parse_args(argv)
    config = _load_config(args.config)
    settings = _resolve_settings(args, config)

    metrics, y_true, prediction = evaluate(
        args.model,
        args.kdf,
        kinematic_columns=settings["kinematic_columns"],
        window_size=settings["window_size"],
        prediction_lag=settings["prediction_lag"],
        dof_names=settings["dof_names"],
        kdf_format=settings["kdf_format"],
        postprocessing=settings["postprocessing"],
    )

    print(json.dumps(metrics, indent=2))

    if args.output:
        _save_results(args.output, metrics, y_true, prediction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
