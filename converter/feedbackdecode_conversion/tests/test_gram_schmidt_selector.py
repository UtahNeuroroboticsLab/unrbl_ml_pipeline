# feedbackdecode_conversion/tests/test_gram_schmidt_selector.py
# ----------------------------
# Author: Leonardo M. Ferrisi
# Date: 2026-12-04
# Version: 1.0
# Description: Unit tests for gram_schmidt_selector.py on synthetic data, so
# they need no lab files: .kef parsing (CRLF lines), the random/sequential trial
# rule, the MATLAB truncation, lag search, the correlation prescreen, the
# Gram-Schmidt pick order, the fraction mapping, bad feature removal and the
# FeedbackDecode panel numbering. Parity with real decoders (KalmanIdxs and Lag
# from a FeedbackDecode .mat) is checked by hand with --check-mat; see the README.

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gram_schmidt_selector as selector  # noqa: E402

FEATURES = selector.TOTAL_FEATURE_COUNT
DOFS = 12


def movement_matrix(dof_index, direction=1):
    """A 12 x 4 MvntMat that moves one DOF (0-based) in one direction."""
    matrix = np.zeros((DOFS, 4))
    matrix[dof_index, 0] = direction
    return matrix


def kef_line(target_on, trial_end, matrix):
    """One .kef line in FeedbackDecode's MATLAB syntax."""
    rows = ''.join(','.join(f'{value:g}' for value in row) + ';' for row in matrix)
    return f'SS.TargOnTS={target_on};SS.TrialTS={trial_end};SS.MvntMat=[{rows}];'


def write_kef(folder, lines, newline='\r\n'):
    path = Path(folder) / 'session.kef'
    path.write_bytes(newline.join(lines).encode('utf-8') + newline.encode('utf-8'))
    return path


def write_kdf(folder, timestamps, features, kinematics):
    """A .kdf with header [version, nFeatures, nKinematics, nTargets, nKalman] and no targets or outputs."""
    path = Path(folder) / 'session.kdf'
    header = np.array([1, features.shape[1], kinematics.shape[1], 0, 0], dtype='<f4')
    rows = np.column_stack([timestamps, features, kinematics]).astype('<f4')
    path.write_bytes(header.tobytes() + rows.tobytes())
    return path


class KefTests(unittest.TestCase):
    def test_crlf_lines_are_split_and_incomplete_lines_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = write_kef(folder, [
                kef_line(100, 200, movement_matrix(0)),
                'SS.TargOnTS=300;SS.MvntMat=[0,0,0,0;];',
                kef_line(400, 500, movement_matrix(1, -1)),
            ])
            trials = selector.parse_kef(path)
        self.assertEqual([trial['TargOnTS'] for trial in trials], [100.0, 400.0])
        self.assertEqual(trials[1]['MvntMat'].shape, (DOFS, 4))
        self.assertEqual(trials[1]['MvntMat'][1, 0], -1.0)

    def test_bare_newlines_are_not_line_breaks(self) -> None:
        # parseKEF.m splits on '\r\n' only; a '\n' file reads as one line (first trial only).
        with tempfile.TemporaryDirectory() as folder:
            path = write_kef(folder, [kef_line(100, 200, movement_matrix(0)), kef_line(400, 500, movement_matrix(1))], '\n')
            trials = selector.parse_kef(path)
        self.assertEqual(len(trials), 1)

    def test_random_versus_blocked_trials(self) -> None:
        a = {'MvntMat': movement_matrix(0)}
        b = {'MvntMat': movement_matrix(1)}
        self.assertFalse(selector.is_rand_trials([a, a, b, b]))
        self.assertTrue(selector.is_rand_trials([a, b, a, b]))


class TrainingDataTests(unittest.TestCase):
    def make_session(self, folder, matrices):
        """Ten frames per trial window, five idle frames between trials."""
        timestamps = np.arange(100, dtype=float) * 10.0
        features = np.tile(np.arange(100, dtype=float)[:, None], (1, FEATURES))
        kinematics = np.zeros((100, DOFS))
        lines = []
        for trial, matrix in enumerate(matrices):
            first = 5 + trial * 15
            lines.append(kef_line(timestamps[first], timestamps[first + 9], matrix))
        return write_kdf(folder, timestamps, features, kinematics), write_kef(folder, lines)

    def test_random_trials_keep_every_window_minus_the_last_frame(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            kdf, kef = self.make_session(folder, [movement_matrix(0), movement_matrix(1), movement_matrix(0)])
            X, Z, used = selector.parse_training_data(kef, kdf)
        self.assertEqual(used, 3)
        frames = list(range(5, 15)) + list(range(20, 30)) + list(range(35, 44))
        np.testing.assert_array_equal(Z[0], frames)
        self.assertEqual(X.shape, (DOFS, len(frames)))

    def test_blocked_trials_skip_the_first_of_each_block(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            matrices = [movement_matrix(0), movement_matrix(0), movement_matrix(1), movement_matrix(1)]
            kdf, kef = self.make_session(folder, matrices)
            _, Z, used = selector.parse_training_data(kef, kdf)
        self.assertEqual(used, 2)
        np.testing.assert_array_equal(Z[0], list(range(20, 30)) + list(range(50, 59)))


class SelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        frames = 400
        self.flex = np.clip(np.sin(np.linspace(0, 12 * np.pi, frames)), 0, None)
        self.extend = np.clip(np.cos(np.linspace(0, 9 * np.pi, frames)), 0, None)
        self.X = np.zeros((DOFS, frames))
        self.X[0] = self.flex
        self.X[1] = -self.extend
        self.noise = rng.normal(0, 1, (FEATURES, frames))

    def test_best_lag_finds_a_known_delay(self) -> None:
        Z = 0.05 * self.noise
        Z[:40] += np.roll(self.flex, -3)
        lag, shifted = selector.best_lag(self.X, Z, [])
        self.assertEqual(lag, 3)
        np.testing.assert_allclose(shifted, np.roll(Z, 3, axis=1))

    def test_bad_features_do_not_steer_the_lag(self) -> None:
        # Most features favour a positive lag, but they are marked bad (1-based 1..300).
        # The uncentered correlation also sees the extension row, so peaks sit near, not on, +3 / -5.
        Z = 0.05 * self.noise
        Z[:300] += np.roll(self.flex, -3)
        Z[300:340] += np.roll(self.flex, 5)
        self.assertGreater(selector.best_lag(self.X, Z, [])[0], 0)
        lag, _ = selector.best_lag(self.X, Z, list(range(1, 301)))
        # NaN columns drop out of the mean, which equals running without those features.
        self.assertEqual(lag, selector.best_lag(self.X, Z[300:], [])[0])
        self.assertLess(lag, 0)

    def test_prescreen_orders_by_direction_then_strength(self) -> None:
        Z = self.noise.copy()
        Z[10] = self.flex + 0.2 * self.noise[10]
        Z[20] = self.flex + 1.0 * self.noise[20]
        Z[30] = self.extend + 0.1 * self.noise[30]
        order = selector.correlation_prescreen(self.X, Z)
        # DOF 1 flexion first (strongest first), then DOF 2 extension; noise stays below 0.3.
        self.assertEqual(order, [10, 20, 30])

    def test_gram_schmidt_skips_a_redundant_copy(self) -> None:
        Z = 0.01 * self.noise
        Z[10] += self.flex
        Z[11] += 2 * self.flex
        Z[30] += self.extend
        picked, candidates = selector.gram_schmidt_select(self.X, Z, 2)
        self.assertEqual(sorted(candidates), [10, 11, 30])
        self.assertEqual(len(picked), 2)
        self.assertIn(30, picked)
        self.assertEqual(len({10, 11} & set(picked)), 1)

    def test_gram_schmidt_stops_at_max_chans_or_candidates(self) -> None:
        Z = 0.01 * self.noise
        Z[10] += self.flex
        Z[30] += self.extend
        picked, _ = selector.gram_schmidt_select(self.X, Z, 48)
        self.assertEqual(sorted(picked), [10, 30])
        picked, _ = selector.gram_schmidt_select(self.X, Z, 0)
        self.assertEqual(picked, [])


class FractionAndPanelTests(unittest.TestCase):
    def test_fraction_maps_to_a_floor_of_720(self) -> None:
        self.assertEqual(selector.max_chans_from_fraction(None), 48)
        self.assertEqual(selector.max_chans_from_fraction(0.0667), 48)
        self.assertEqual(selector.max_chans_from_fraction(0.5), 360)
        self.assertEqual(selector.max_chans_from_fraction(1.0), 720)
        for fraction in (0.0, -0.1, 1.5):
            with self.assertRaises(SystemExit):
                selector.max_chans_from_fraction(fraction)

    def test_bad_indices_parse_and_range_check(self) -> None:
        self.assertEqual(selector.parse_bad_indices('1, 16 28'), [1, 16, 28])
        self.assertEqual(selector.parse_bad_indices(None), [])
        with self.assertRaises(SystemExit):
            selector.parse_bad_indices('721')

    def test_manifest_splits_neural_emg_and_panel_numbering(self) -> None:
        result = {
            'frames': 10, 'trials_used': 1, 'max_lag_frames': -2, 'prescreened_count': 4,
            'pick_order_kdf_1based': [273, 50, 193, 272],
            'selected_kdf_1based': [50, 193, 272, 273],
            'trained_dofs_1based': [1, 2], 'kalman_gain': [[1, 0], [0, 1]],
        }
        manifest = selector.build_manifest(result, 'a.kdf', 'a.kef', None, 48, [])
        self.assertEqual(manifest['neural_indices_selected'], [50])
        self.assertEqual(manifest['emg_feature_indices_0based'], [0, 79, 80])
        self.assertEqual(manifest['feedbackdecode_panel']['KalmanEMG'], [201, 280])
        self.assertEqual(manifest['feedbackdecode_panel']['KEMGExtra'], [281])
        self.assertEqual(manifest['feedbackdecode_panel']['Lag'], -2)
        self.assertEqual(len(manifest['features']), 3)


if __name__ == '__main__':
    unittest.main()
