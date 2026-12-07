"""The ordered BRIDGE feature IDs must survive training-config generation and export."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unrbl_ml_pipeline.training.config import load_jsonc

ROOT = Path(__file__).resolve().parents[1]
configure_training = runpy.run_path(str(ROOT / "feedbackdecode-port.py"))["configure_training"]
bridge_feature_ids = runpy.run_path(str(ROOT / "examples/classproj_onnx/export_bridge_onnx.py"))["bridge_feature_ids"]


class FeedbackDecodeTrainingInputTests(unittest.TestCase):
    def test_selected_and_full_input_configs(self):
        ids = [527, 0, 17]
        manifest = {
            "inputs": {"features": [{"kdf_feature_index_0based": 200}]},
            "outputs": {"states": [
                {"active": True, "feedbackdecode_dof_1based": i + 1, "name": f"dof{i}"}
                for i in range(6)
            ]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            selection = folder / "run_gram_schmidt.json"
            selection.write_text(json.dumps({"emg_feature_indices_0based": ids}))
            for answer, columns, width, export_ids in (
                ("y", [719, 192, 209], 3, ids),
                ("n", "emg", 528, None),
            ):
                with self.subTest(answer=answer), patch("builtins.input", side_effect=[
                    "y", "mamba_decoder", "", answer, answer, "n"
                ]):
                    configure_training(folder, manifest, [folder / "recording.kdf"], selection)
                    config = load_jsonc(folder / f"{answer}_config_train.jsonc")
                    self.assertEqual(config["data"]["feature_column_indices"], columns)
                    self.assertNotIn("select_features", config["preprocessing_steps"])
                    self.assertEqual(bridge_feature_ids(config, width), export_ids)

    def test_five_target_confirmation(self):
        names = ["flip", "ind", "mid", "ring", "lit"]
        manifest = {"outputs": {"states": [
            {"active": True, "feedbackdecode_dof_1based": i, "name": name}
            for i, name in enumerate(names, 1)
        ]}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            selection = folder / "selection.json"
            selection.write_text(json.dumps({"emg_feature_indices_0based": [17]}))
            answers = ["y", "cnn_decoder"]
            with patch("builtins.input", side_effect=[*answers, "n"]), patch("builtins.print") as printed:
                configure_training(folder, manifest, [], selection)
                self.assertIn("sixth active movement target", printed.call_args.args[0])
                self.assertEqual(list(folder.glob("*_config_train.jsonc")), [])
            with patch("builtins.input", side_effect=[*answers, "y", "", "n", "five", "n"]):
                configure_training(folder, manifest, [], selection)
            config = load_jsonc(folder / "five_config_train.jsonc")
            self.assertEqual(config["data"]["dof_names"], names)
            self.assertEqual(config["data"]["kinematic_column_indices"], list(range(5)))
            self.assertIs(config["bridge_export"]["append_zero_thumbint"], True)
