# feedbackdecode_conversion/tests/test_kalman_filter_converter.py
# ----------------------------
# Author: Leonardo M. Ferrisi
# Date: 2026-11-25
# Version: 1.0
# Description: Unit tests for the FeedbackDecode Kalman converter that need no
# lab data: Kalman type handling, the in-filter state clip, active DOFs, panel
# settings from an SSStruct, the decode window from EventParams, and the
# post-processing used for live parity. Real-decoder checks (live parity against
# a TaskData .kdf) are run by hand with --task-kdf; see the converter README.

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kalman_filter_converter as converter  # noqa: E402


class KalmanTypeTests(unittest.TestCase):
    def test_mean_and_standard_by_name_or_panel_number(self) -> None:
        self.assertEqual(converter.normalize_kalman_type('Mean'), 'mean')
        self.assertEqual(converter.normalize_kalman_type('Standard'), 'standard')
        self.assertEqual(converter.normalize_kalman_type(np.uint8(1)), 'mean')
        self.assertEqual(converter.normalize_kalman_type(0), 'standard')

    def test_other_types_fail_naming_the_type(self) -> None:
        for kalman_type in ('Refit', 'LinSVReg', 'DWPRR', 7):
            with self.assertRaises(SystemExit) as raised:
                converter.normalize_kalman_type(kalman_type)
            self.assertIn(str(kalman_type), str(raised.exception))

    def test_initial_state_has_bias_only_for_mean(self) -> None:
        np.testing.assert_array_equal(converter.initial_state(3, 'mean'), [0, 0, 1])
        np.testing.assert_array_equal(converter.initial_state(3, 'standard'), [0, 0, 0])


class StateClipTests(unittest.TestCase):
    """FeedbackDecode clips each movement state to [-1/gain_extension, 1/gain_flexion]."""

    def test_bounds_follow_the_gains_and_zero_gain_is_unbounded(self) -> None:
        self.assertEqual(converter.state_bounds([1.0, 0.0]), (None, 1.0))
        self.assertEqual(converter.state_bounds([2.0, 0.5]), (-2.0, 0.5))
        lower, upper = converter.bounds_arrays(np.array([[1.0, 0.0], [1.0, 1.0]]))
        np.testing.assert_array_equal(lower, [-np.inf, -1.0])
        np.testing.assert_array_equal(upper, [1.0, 1.0])

    def test_filter_clips_movements_every_frame_and_leaves_the_bias_alone(self) -> None:
        # One movement plus bias; a large constant input drives the movement past 1.
        A = np.eye(2)
        H = np.array([[1.0, 0.0]])
        K = np.array([[1.0], [0.0]])
        x0 = np.array([0.0, 1.0])
        features = np.full((1, 5), 4.0)
        bounds = converter.bounds_arrays(np.array([[1.0, 0.0]]))

        clipped = converter.run_fixed_gain(A, H, K, features, x0, bounds)
        unclipped = converter.run_fixed_gain(A, H, K, features, x0)

        np.testing.assert_array_equal(clipped[0], [1.0] * 5)
        np.testing.assert_array_equal(clipped[1], [1.0] * 5)
        self.assertEqual(unclipped[0, -1], 4.0)

    def test_active_positions_are_movements_whose_training_kinematics_vary(self) -> None:
        kinematics = np.zeros((4, 10))
        kinematics[0, 3] = 1.0
        kinematics[2, 5] = -1.0
        self.assertEqual(converter.find_active_positions(kinematics, 4), [0, 2])


class PostProcessTests(unittest.TestCase):
    """Mirror of src/training/feedbackDecodePostProcess.ts, used for live parity."""

    def test_threshold_rescale_and_limit_extension(self) -> None:
        states = np.array([[0.1, 0.6, -0.6], [0.1, 0.6, -0.6]])
        gains = np.array([[1.0, 1.0], [1.0, 1.0]])
        thresholds = np.array([[0.2, 0.2], [0.2, 0.2]])

        with_limit = converter.post_process(states, [1, 6], gains, thresholds, limit_extension=True)
        np.testing.assert_allclose(with_limit[0], [0.0, 0.5, 0.0])     # DOF 1: extension clipped to 0
        np.testing.assert_allclose(with_limit[1], [0.0, 0.5, -0.5])    # DOF 6: LimitExt applies to 1-5 only

        without_limit = converter.post_process(states, [1, 6], gains, thresholds, limit_extension=False)
        np.testing.assert_allclose(without_limit[0], [0.0, 0.5, -0.5])


class PanelSettingsTests(unittest.TestCase):
    def _write_ss_struct(self, folder: Path, ctrl_mode: list[str], limit_ext: int, dyn_flag: int) -> Path:
        import scipy.io as sio

        path = folder / 'SSStruct_test.mat'
        session = {
            'CtrlMode': np.array(ctrl_mode, dtype=object),
            'LimitExt': limit_ext,
            'DynFlag': dyn_flag,
        }
        sio.savemat(str(path), {'SS': session})
        return path

    def test_reads_ctrl_mode_per_movement_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = self._write_ss_struct(Path(folder), ['Position'] * 12, limit_ext=0, dyn_flag=0)
            panel = converter.read_panel_settings(path, [1, 2])
        self.assertEqual(panel['ctrl_mode'], ['Position', 'Position'])
        self.assertFalse(panel['limit_extension'])
        self.assertFalse(panel['dynamic_thresholds'])
        self.assertEqual(panel['source'], 'SSStruct_test.mat')

    def test_without_ss_struct_the_assumptions_are_labelled(self) -> None:
        panel = converter.read_panel_settings(None, [1, 2, 3])
        self.assertIn('assumed', panel['source'])
        self.assertTrue(panel['limit_extension'])

    def test_non_position_mode_or_dynamic_thresholds_fail(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            modes = ['Position'] * 12
            modes[1] = 'Velocity'
            path = self._write_ss_struct(Path(folder), modes, limit_ext=1, dyn_flag=0)
            with self.assertRaises(SystemExit) as raised:
                converter.read_panel_settings(path, [1, 2])
            self.assertIn('Velocity', str(raised.exception))

            path = self._write_ss_struct(Path(folder), ['Position'] * 12, limit_ext=1, dyn_flag=1)
            with self.assertRaises(SystemExit):
                converter.read_panel_settings(path, [1, 2])


class DecodeWindowTests(unittest.TestCase):
    """ApplyTraining events say when a decoder went live, by training .kdf and features."""

    def _event_params(self, folder: Path) -> Path:
        path = folder / 'EventParams_test.txt'
        path.write_text(
            'InitParameters:SS.KalmanType=\'Mean\';SS.LimitExt=0;\n'
            "ApplyTraining:SS.EventID=1;SS.KalmanEMG=[208,210];SS.KEMGExtra=[300];"
            "SS.KDFFile='TrainingData_A.kdf';SS.NIPTime=1000;\n"
            "ApplyTraining:SS.EventID=2;SS.KalmanEMG=[208,210];SS.KEMGExtra=[300];"
            "SS.KDFFile='TrainingData_B.kdf';SS.NIPTime=5000;\n"
            "ApplyTraining:SS.EventID=3;SS.KalmanEMG=[208];SS.KEMGExtra=[400];"
            "SS.KDFFile='TrainingData_C.kdf';SS.NIPTime=9000;\n"
        )
        return path

    def test_matches_kdf_name_and_features_up_to_a_numbering_offset(self) -> None:
        # The .mat numbers these features 8 lower than EventParams does.
        with tempfile.TemporaryDirectory() as folder:
            path = self._event_params(Path(folder))
            start, end, matched = converter.find_decode_window(path, [200, 202, 292], 'TrainingData_B.kdf')
        self.assertEqual((start, end, matched), (5000.0, 9000.0, 1))

    def test_no_match_fails_with_the_fallback_flag(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = self._event_params(Path(folder))
            with self.assertRaises(SystemExit) as raised:
                converter.find_decode_window(path, [1, 2, 3], 'TrainingData_B.kdf')
            self.assertIn('--decode-start', str(raised.exception))


if __name__ == '__main__':
    unittest.main()
