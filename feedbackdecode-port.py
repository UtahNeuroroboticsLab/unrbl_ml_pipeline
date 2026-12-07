"""Convert a FeedbackDecode run, select features, and optionally train another model."""

# How to run this script (Bash)
# -----------------------------
# 1. Open a terminal and run these two commands:
#
#    cd /home/leonardo/unrbl_ml_pipeline
#    .venv/bin/python feedbackdecode-port.py converter/feedbackdecode_conversion/data/BIGNAME
#
#    For another run, replace converter/feedbackdecode_conversion/data/BIGNAME
#    with the run folder's path. Put the path in double quotes if it has spaces.
#
# 2. At the "Training set" prompt, press Enter to use training_set3 for BIGNAME.
#    At "KDF for sanity check", press Enter to use TrainingData_20261203-160754_162116.kdf.
#    For other runs, a decoder prompt appears first if several TrainingData_*.mat
#    files exist. At any prompt, type a listed number or a file path and press
#    Enter. Relative paths are checked first from the directory where you ran
#    the command, then from the run folder. Type paths with spaces as plain text.
#
# 3. Gram-Schmidt runs automatically on the latest training KDF by recording
#    timestamp. Its same-stem .kef file must be in the run folder.
#
#    For BIGNAME, the script writes these two files inside BIGNAME, replacing
#    existing files with the same names:
#      TrainingData_20261203-160754_162116_162953.json        (Kalman decoder)
#      TrainingData_20261203-160754_162116_gram_schmidt.json  (feature indices)
#
# 4. To configure another model, answer y, choose a model by number or name,
#    then choose training KDFs by number (e.g. 3 or 1,3). Press Enter for all
#    *.kdf files directly in the run folder. At the Gram-Schmidt prompt, answer y
#    to train on the ordered EMG features from the generated selection JSON.
#    The latest recording's Gram-Schmidt selection can differ from that decoder's.
#    Press Enter for all 528 incoming EMG features. Enter a config name (e.g. hand_cnn
#    writes hand_cnn_config_train.jsonc inside the run folder).
#    Answer y to start training, or press Enter to print the Bash command for later.
#    With five active targets, confirm a constant-zero sixth BRIDGE output
#    named thumbint, or stop and retry training with a sixth active movement.
#    For a windowed Keras model, export the finished run with:
#    .venv/bin/python examples/classproj_onnx/export_bridge_onnx.py <run_directory>
#    Load the resulting model.onnx and model.bridge.json in BRIDGE. For selected
#    inputs, load the same *_gram_schmidt.json in the upstream Feature Selector.

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timedelta
from glob import escape
from pathlib import Path

from converter.feedbackdecode_conversion.kalman_filter_converter import convert, print_summary


HAND_DOF_NAMES = dict(enumerate(("thumb", "index", "middle", "ring", "little", "thumbint"), start=1))


def latest_training_kdf(kdfs):
    recordings = []
    for path in kdfs:
        match = re.fullmatch(r"TrainingData_(\d{8}-\d{6})_(\d{6})\.kdf", path.name)
        if match:
            session = datetime.strptime(match[1], "%Y%m%d-%H%M%S")
            start = datetime.combine(session.date(), datetime.strptime(match[2], "%H%M%S").time())
            if start < session:
                start += timedelta(days=1)
            recordings.append((start, path))
    if not recordings:
        raise SystemExit("Gram-Schmidt requires a TrainingData_<YYYYMMDD-HHMMSS>_<HHMMSS>.kdf in the run folder.")
    return max(recordings)[1]


def choose_file(folder, label, candidates, default=None, pattern="*"):
    for number, path in enumerate(candidates, 1):
        print(f"  {number}. {path.name}")
    hint = f" [Enter for {default.name}]" if default else ""
    while True:
        answer = input(f"{label} (number or path){hint}: ").strip()
        if not answer and default:
            return default
        if answer.isdecimal() and 1 <= int(answer) <= len(candidates):
            return candidates[int(answer) - 1]
        entered = Path(answer).expanduser()
        for path in (entered, folder / entered):
            if path.is_file() and path.match(pattern):
                return path
        print(f"Choose a listed file or enter a path to an existing {pattern} file.")


def ask_yes_no(question):
    while True:
        answer = input(f"{question} [y/N] ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("", "n", "no"):
            return False
        print("Enter y or n.")


def choose_training_kdfs(kdfs):
    print("KDF files for model training")
    for number, path in enumerate(kdfs, 1):
        print(f"  {number}. {path.name}")
    while True:
        answer = input("Choose one or more numbers separated by commas [Enter for all]: ").strip()
        if answer.lower() in ("", "all"):
            return "*.kdf"
        entries = [entry.strip() for entry in answer.split(",")]
        if all(entry.isdecimal() and 1 <= int(entry) <= len(kdfs) for entry in entries):
            indices = sorted({int(entry) - 1 for entry in entries})
            return [escape(kdfs[index].name) for index in indices]
        print("Enter listed numbers, for example 1 or 1,3.")


def configure_training(folder, manifest, kdfs, selection_path):
    movements = [state for state in manifest["outputs"]["states"] if state.get("active")]
    if len(movements) == 5:
        print("Five active movement targets detected. Choose y below to configure a model. "
              "For a neural model, you will confirm whether thumbint should be fixed at zero.")
    if not ask_yes_no("Create a training config for another model?"):
        return

    from unrbl_ml_pipeline import models
    from unrbl_ml_pipeline.training.config import resolve_config

    names = models.list_models()
    for number, name in enumerate(names, 1):
        print(f"  {number}. {name}")
    while True:
        model = input("Training model (number or name): ").strip().lower().replace("-", "_")
        if model.isdecimal() and 1 <= int(model) <= len(names):
            model = names[int(model) - 1]
        if model in names:
            break
        print("Choose a listed model.")

    is_keras = models.get_model_type(model) == "keras"
    if is_keras and len(movements) != 6:
        if len(movements) == 5:
            if not ask_yes_no("Found five active movement targets. Was this intentional? "
                              "Choose y to fix the sixth BRIDGE output (thumbint) at zero, "
                              "or n to stop and retry."):
                print("Retry FeedbackDecode training with a sixth active movement target, then rerun this script.")
                return
            if "thumbint" in [m["name"] for m in movements]:
                print("An active movement already uses the name thumbint. Check the target names and retry.")
                return
        else:
            print(f"This decoder has {len(movements)} active Kalman targets. "
                  "BRIDGE requires six distinct outputs. Retry training with six active targets for BRIDGE.")
    config = resolve_config(model, user_config={
        "data": {
            "base_dir": ".", "kdf_glob": choose_training_kdfs(kdfs), "kdf_format": "five_section",
            "feature_column_indices": "emg",
            "kinematic_column_indices": [m["feedbackdecode_dof_1based"] - 1 for m in movements],
            "dof_names": [m["name"] for m in movements],
        },
        "output_dir": "outputs",
    })
    if is_keras and len(movements) == 5:
        config["bridge_export"] = {"append_zero_thumbint": True}
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    emg_ids = selection["emg_feature_indices_0based"]
    config["data"]["num_raw_features"] = 720
    if ask_yes_no(f"Use the {len(emg_ids)} Gram-Schmidt EMG features from {selection_path.name}? "
                  "Choose n for all 528 incoming EMG features."):
        if (not emg_ids or any(type(i) is not int or not 0 <= i < 528 for i in emg_ids)
                or len(set(emg_ids)) != len(emg_ids)):
            raise SystemExit(f"{selection_path} must contain distinct EMG feature IDs in 0..527.")
        columns = [192 + i for i in emg_ids]
        config["data"]["feature_column_indices"] = columns
        kalman_columns = [f["kdf_feature_index_0based"] for f in manifest["inputs"]["features"]]
        if columns != kalman_columns:
            print("The selected EMG inputs differ from the converted Kalman decoder's ordered inputs.")
    # Both choices specify the final model inputs at KDF load time.
    if "select_features" in config.get("preprocessing_steps", []):
        config["preprocessing_steps"].remove("select_features")
    suffix = "_config_train.jsonc"
    while True:
        name = input(f"Config filename or prefix (e.g. hand_cnn{suffix}): ").strip()
        if name.endswith(suffix):
            name = name[:-len(suffix)]
        if not name or Path(name).name != name or name in (".", ".."):
            print("Enter a filename prefix without directories.")
            continue
        path = folder / (name + suffix)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write("// Training paths are relative to this config file.\n")
                json.dump(config, stream, indent=2)
                stream.write("\n")
        except FileExistsError:
            print(f"{path} already exists. Choose another name.")
            continue
        break

    print(f"Wrote {path}")
    command = [sys.executable, "-m", "unrbl_ml_pipeline.cli", "--config", str(path.resolve())]
    if ask_yes_no("Start training now?"):
        raise SystemExit(subprocess.run(command).returncode)
    print("Run this command to start training:")
    print(shlex.join(command))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, help="Folder containing TrainingData_*.mat")
    folder = parser.parse_args().run_folder.expanduser()
    if not folder.is_dir():
        parser.error(f"Run folder does not exist: {folder}")
    decoders = sorted(p for p in folder.glob("TrainingData_*.mat") if p.is_file())
    if not decoders:
        parser.error(f"No TrainingData_*.mat decoder in {folder}")
    if len(decoders) == 1:
        decoder = decoders[0]
    else:
        print("Available Kalman decoders")
        decoder = choose_file(folder, "Decoder", decoders, pattern="TrainingData_*.mat")
    print(f"Converting {decoder.name}")

    training_sets = sorted(p for p in folder.glob("training_set*") if p.is_file())
    training_set = choose_file(folder, "Training set", training_sets,
                               training_sets[0] if len(training_sets) == 1 else None)
    matching_kdf = decoder.with_name(decoder.stem.rsplit("_", 1)[0] + ".kdf")
    kdfs = sorted(p for p in folder.glob("*.kdf") if p.is_file())
    kdf = choose_file(folder, "KDF for sanity check", kdfs,
                      matching_kdf if matching_kdf in kdfs else None, "*.kdf")
    panel = decoder.with_name(f"SSStruct_{decoder.stem.split('_')[1]}.mat")
    is_task = kdf.name.startswith("TaskData_")
    manifest, output = convert(
        decoder, decoder.with_suffix(""), training_set_path=training_set,
        kdf_path=None if is_task else kdf, task_kdf_path=kdf if is_task else None,
        ss_struct_path=panel if panel.is_file() else None, dof_name_overrides=HAND_DOF_NAMES,
    )
    print_summary(manifest, output)

    latest = latest_training_kdf(kdfs)
    print(f"Running Gram-Schmidt on {latest.name}", flush=True)
    selector = Path(__file__).resolve().parent / "converter/feedbackdecode_conversion/gram_schmidt_selector.py"
    process = subprocess.run([sys.executable, str(selector), str(latest)])
    if process.returncode:
        raise SystemExit(process.returncode)
    configure_training(folder, manifest, kdfs, latest.with_name(latest.stem + "_gram_schmidt.json"))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("Conversion cancelled.") from None
