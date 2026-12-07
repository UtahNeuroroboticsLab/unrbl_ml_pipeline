#!/usr/bin/env python3
# feedbackdecode_conversion/kalman_filter_converter.py
# ----------------------------
# Author: Leonardo M. Ferrisi
# Date: 2026-11-20 (Standard type, panel settings and live parity 2026-11-25)
# Version: 1.3
# Description: Converts a trained FeedbackDecode Kalman filter (.mat saved next to
# its training .kdf) into one JSON file holding the filter matrices and a readable
# list of exactly which features go in and which movements come out.
#
# Supported FeedbackDecode Kalman types:
#   Mean     - one state per trained movement plus a constant bias state (kalman_test_bias)
#   Standard - one state per DOF, no bias state (kalman_test)
# Both clip each movement state inside the filter to [-1/gain_extension,
# 1/gain_flexion] every frame (confirmed against FeedbackDecode's live output).
#
# Usage:
#   python kalman_filter_converter.py TrainingData_..._123447_123759.mat
#   python kalman_filter_converter.py model.mat --kdf TrainingData_..._123447.kdf
#   python kalman_filter_converter.py model.mat --training-set ../training_set --out my_model
#   python kalman_filter_converter.py model.mat --ss-struct SSStruct_<session>.mat
#   python kalman_filter_converter.py model.mat --task-kdf TaskData_<session>.kdf
#
# Requirements: numpy, scipy

import argparse
import json
from pathlib import Path

import numpy as np

CONVERTER_VERSION = 3

# FeedbackDecode KalmanType (name or panel number) --> converter type. Other
# types (Refit, LinSVReg, NonLinSVReg, DWPRR, AdaptKF, ...) are not supported.
SUPPORTED_KALMAN_TYPES = {
    'mean': 'mean', '1': 'mean',
    'standard': 'standard', '0': 'standard',
}

# FeedbackDecode applies LimitExt to DOFs 1-5 only (the thumb and fingers).
LIMIT_EXTENSION_MAX_DOF = 5

# Assumed panel settings when no SSStruct is given. These have been BRIDGE's
# defaults; the LF 2026-11-09 session actually ran with LimitExt = 0.
ASSUMED_PANEL = {'ctrl_mode': 'Position', 'limit_extension': True, 'dynamic_thresholds': False}

# Frames at the start of a decode window excluded from the parity summary:
# FeedbackDecode's filter was not exactly at its initial state when it began.
PARITY_STARTUP_FRAMES = 100

# FeedbackDecode feature vector layout, confirmed from the KDF header (720 features)
# and the .mat fields NumNeuralIdxs = 192 and NumEMGIdxs = 528.
NEURAL_FEATURE_COUNT = 192
EMG_SINGLE_ENDED_COUNT = 32
EMG_LEAD_COUNT = 8
EMG_CHANNELS_PER_LEAD = 4

# Fields copied from the .mat into the manifest as-is, so nothing from the
# original training configuration is silently dropped.
METADATA_FIELDS = [
    'KalmanType', 'Lag', 'KernelWidth', 'BaseLoopTime', 'ApplyBaseline', 'FreeParam',
    'ReTrain', 'NumNeuralIdxs', 'NumEMGIdxs', 'NumDOF', 'TargRad',
    'KDFTrainFile', 'KEFTrainFile',
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_feedbackdecode_mat(mat_path):
    """
    Load a FeedbackDecode trained-decoder .mat file.

    @param mat_path - Path to the .mat saved by FeedbackDecode after training.
    @returns dict of the .mat variables with MATLAB structs as attribute objects.
    """
    # Imported here so the layout and KDF helpers can be used with numpy alone
    # (ripple_python_code/tests imports EMG_FEATURE_LAYOUT from this file).
    import scipy.io as sio

    try:
        contents = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:
        raise SystemExit(
            f'{mat_path} is a MATLAB v7.3 (HDF5) file. Re-save it in MATLAB with '
            "save(name, '-v7') or extend this loader with h5py."
        )
    if 'TRAIN' not in contents:
        raise SystemExit(f'{mat_path} has no TRAIN struct, so it is not a trained Kalman decoder.')
    return contents


def normalize_kalman_type(value):
    """
    Map FeedbackDecode's KalmanType (a name like 'Mean' or a panel number) to 'mean' or 'standard'.

    @raises SystemExit naming the type when it is not supported.
    """
    key = str(to_json_value(value)).strip().lower()
    if key.endswith('.0'):
        key = key[:-2]
    if key not in SUPPORTED_KALMAN_TYPES:
        raise SystemExit(
            f"KalmanType '{to_json_value(value)}' is not supported. This converter handles 'Mean' and "
            "'Standard' Kalman decoders; retrain with one of those selected on the FeedbackDecode panel."
        )
    return SUPPORTED_KALMAN_TYPES[key]


def as_int_list(value):
    """Convert a MATLAB scalar or array (possibly empty) to a flat list of ints."""
    return [int(item) for item in np.atleast_1d(value).ravel()]


def to_json_value(value):
    """Convert numpy scalars and arrays into plain JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_movement_names(training_set_path, dof_count):
    """
    Read movement names from a FeedbackDecode training_set file.

    Each line is "name;flag;dof1;dof2;...;duration;": one MOVEMENT per row, one
    4-value group per DOF, where a nonzero first value means the movement drives
    that DOF. Rows are movements, not DOFs: a compound movement ('fist', 'flip')
    drives several DOFs at once. Only a movement that drives exactly one DOF names
    that DOF, and the first such movement wins. DOFs with no single-DOF movement
    keep no name (callers fall back to 'DOF<n>').

    @param training_set_path - Path to the training_set file, or None.
    @param dof_count - Total DOF count in the decoder (NumDOF).
    @returns dict mapping 1-based DOF number to a movement name.
    """
    names = {}
    if training_set_path is None:
        return names

    for line in Path(training_set_path).read_text().splitlines():
        parts = [part for part in line.strip().split(';') if part != '']
        if len(parts) < 2 + dof_count:
            continue
        name = parts[0]
        dof_groups = parts[2:2 + dof_count]
        driven = []
        for dof_index, group in enumerate(dof_groups):
            first_value = float(group.split(',')[0])
            if first_value != 0.0:
                driven.append(dof_index + 1)
        if len(driven) != 1:
            continue
        dof = driven[0]
        if dof not in names:
            names[dof] = name
    return names


# ---------------------------------------------------------------------------
# Input and output description
# ---------------------------------------------------------------------------

def build_emg_feature_layout():
    """
    Rebuild FeedbackDecode's 528 EMG feature definitions, in feature order.

    Mirrors dependencies/genEMGMatrix.m. The 32 channels are 8 leads of 4.
    Features 1-80 are 10 per lead, lead by lead: the 4 single-ended channels,
    then the within-lead differentials 12, 13, 14, 23, 24, 34. Features 81-528
    are every cross-lead pair (a, b) with a < b, in nchoosek(1:32, 2) order.
    A differential is channel a minus channel b.

    @returns list of 528 dicts with the feature kind, lead and channels (1-based).
    """
    layout = []
    within_lead_pairs = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    for lead in range(EMG_LEAD_COUNT):
        first_channel = lead * EMG_CHANNELS_PER_LEAD
        for offset in range(1, EMG_CHANNELS_PER_LEAD + 1):
            layout.append({'kind': 'single-ended', 'lead': lead + 1, 'channels': [first_channel + offset]})
        for first, second in within_lead_pairs:
            layout.append({
                'kind': 'within-lead differential',
                'lead': lead + 1,
                'channels': [first_channel + first, first_channel + second],
            })

    for first in range(1, EMG_SINGLE_ENDED_COUNT + 1):
        for second in range(first + 1, EMG_SINGLE_ENDED_COUNT + 1):
            same_lead = (first - 1) // EMG_CHANNELS_PER_LEAD == (second - 1) // EMG_CHANNELS_PER_LEAD
            if same_lead:
                continue
            layout.append({'kind': 'cross-lead differential', 'channels': [first, second]})

    if len(layout) != 528:
        raise RuntimeError(f'EMG layout has {len(layout)} features, expected 528.')
    return layout


EMG_FEATURE_LAYOUT = build_emg_feature_layout()


def describe_emg_feature(emg_index):
    """
    Describe one EMG feature by its 1-based index within the 528 EMG features.

    @param emg_index - 1-based index within the EMG block.
    @returns dict with the feature kind and channel number(s).
    """
    if emg_index < 1 or emg_index > len(EMG_FEATURE_LAYOUT):
        raise ValueError(f'EMG feature index {emg_index} is outside the 528-feature block.')
    return dict(EMG_FEATURE_LAYOUT[emg_index - 1])


def build_input_list(kalman_indices):
    """
    List every decoder input in the order the filter expects it.

    @param kalman_indices - 1-based KalmanIdxs into the 720-long KDF feature vector.
    @returns list of dicts, one per decoder input.
    """
    inputs = []
    for position, kdf_index in enumerate(kalman_indices):
        entry = {
            'input_position': position,
            'kdf_feature_index_1based': kdf_index,
            'kdf_feature_index_0based': kdf_index - 1,
        }
        if kdf_index > NEURAL_FEATURE_COUNT:
            emg_index = kdf_index - NEURAL_FEATURE_COUNT
            entry['source'] = 'emg'
            entry['emg_feature_index_1based'] = emg_index
            entry.update(describe_emg_feature(emg_index))
        else:
            entry['source'] = 'neural'
            entry['neural_feature_index_1based'] = kdf_index
        inputs.append(entry)
    return inputs


def state_bounds(gain_pair):
    """
    FeedbackDecode's in-filter clip for one movement state: [-1/gain_extension, 1/gain_flexion].

    FeedbackDecode passes these bounds to kalman_test / kalman_test_bias, which
    clip the state every frame. A gain of 0 means that side is unbounded.

    @param gain_pair - [gain_flexion, gain_extension].
    @returns (lower, upper); None for an unbounded side.
    """
    gain_flexion, gain_extension = float(gain_pair[0]), float(gain_pair[1])
    lower = None
    if gain_extension != 0.0:
        lower = -1.0 / gain_extension
    upper = None
    if gain_flexion != 0.0:
        upper = 1.0 / gain_flexion
    return lower, upper


def bounds_arrays(gains):
    """Lower and upper clip arrays for every movement state (-inf / inf where unbounded)."""
    lower = []
    upper = []
    for gain_pair in gains:
        low, high = state_bounds(gain_pair)
        if low is None:
            low = -np.inf
        if high is None:
            high = np.inf
        lower.append(low)
        upper.append(high)
    return np.array(lower), np.array(upper)


def find_active_positions(training_kinematics, movement_count):
    """
    State positions whose training kinematics vary, so the movement was actually trained.

    Standard decoders keep a state for all 12 DOFs; untrained DOFs never move.

    @param training_kinematics - subX, shaped [movement][time].
    @returns list of 0-based state positions.
    """
    active = []
    for position in range(movement_count):
        if np.ptp(training_kinematics[position]) > 0:
            active.append(position)
    return active


def build_output_list(kalman_type, movement_dofs, movement_names, gains, thresholds, active_positions):
    """
    List every decoder output in state order (and, for Mean, the constant bias state last).

    @param kalman_type - 'mean' or 'standard'.
    @param movement_dofs - 1-based KalmanMvnts (DOF numbers in the 12-DOF space).
    @param movement_names - dict from DOF number to name (may be empty).
    @param gains - KalmanGain, one row per movement.
    @param thresholds - KalmanThresh, one row per movement.
    @param active_positions - State positions that were trained (see find_active_positions).
    @returns list of dicts, one per Kalman state.
    """
    outputs = []
    for position, dof in enumerate(movement_dofs):
        if dof in movement_names:
            name = movement_names[dof]
        else:
            name = f'DOF{dof}'
        lower, upper = state_bounds(gains[position])
        outputs.append({
            'state_position': position,
            'feedbackdecode_dof_1based': dof,
            'name': name,
            'active': position in active_positions,
            'gain': gains[position].tolist(),
            'threshold': thresholds[position].tolist(),
            'state_bounds': [lower, upper],
        })
    if kalman_type == 'mean':
        outputs.append({
            'state_position': len(movement_dofs),
            'name': 'bias',
            'note': 'Constant state held at 1 (A = 1, W = 0). It lets H carry a per-feature offset. Not a movement.',
        })
    return outputs


# ---------------------------------------------------------------------------
# Kalman math
# ---------------------------------------------------------------------------

def initial_state(state_count, kalman_type):
    """FeedbackDecode starts every movement at 0; a Mean decoder's bias state starts at 1."""
    state = np.zeros(state_count)
    if kalman_type == 'mean':
        state[-1] = 1.0
    return state


def clip_movement_states(state, bounds):
    """Apply FeedbackDecode's in-filter clip to the movement states (bias untouched)."""
    if bounds is None:
        return state
    lower, upper = bounds
    movement_count = len(lower)
    state[:movement_count] = np.clip(state[:movement_count], lower, upper)
    return state


def run_kalman(A, W, H, Q, features, x0, bounds=None):
    """
    Run the time-varying gain Kalman filter over a feature sequence.

    @param features - Array shaped [feature][time].
    @param x0 - Initial state.
    @param bounds - (lower, upper) movement clip from bounds_arrays(), or None for none.
    @returns Array of states shaped [state][time].
    """
    state_count = A.shape[0]
    identity = np.eye(state_count)
    state = x0.copy()
    covariance = np.zeros((state_count, state_count))
    states = []
    for observation in features.T:
        state = A @ state
        covariance = A @ covariance @ A.T + W
        innovation_covariance = H @ covariance @ H.T + Q
        gain = covariance @ H.T @ np.linalg.inv(innovation_covariance)
        state = state + gain @ (observation - H @ state)
        covariance = (identity - gain @ H) @ covariance
        state = clip_movement_states(state, bounds)
        states.append(state.copy())
    return np.array(states).T


def run_fixed_gain(A, H, K, features, x0, bounds=None):
    """
    Run the filter with a precomputed steady-state gain (BRIDGE PositionKalman form).

    @param bounds - (lower, upper) movement clip from bounds_arrays(), or None for none.
    """
    state = x0.copy()
    states = []
    for observation in features.T:
        state = A @ state
        state = state + K @ (observation - H @ state)
        state = clip_movement_states(state, bounds)
        states.append(state.copy())
    return np.array(states).T


def post_process(states, movement_dofs, gains, thresholds, limit_extension):
    """
    FeedbackDecode Position-mode gain and threshold post-processing.

    Mirrors src/training/feedbackDecodePostProcess.ts (the runtime version);
    used here only to compare against FeedbackDecode's live output.

    @param states - Movement states shaped [movement][time].
    @returns Outputs shaped [movement][time].
    """
    outputs = np.zeros_like(states)
    for position, dof in enumerate(movement_dofs):
        estimate = states[position]
        is_flexion = estimate >= 0
        flexion = (estimate * gains[position, 0] - thresholds[position, 0]) / (1 - thresholds[position, 0])
        extension = (estimate * gains[position, 1] + thresholds[position, 1]) / (1 - thresholds[position, 1])
        output = np.where(is_flexion, flexion, extension)
        inside_threshold = (is_flexion & (output < 0)) | (~is_flexion & (output > 0))
        output = np.where(inside_threshold, 0.0, output)
        output = np.clip(output, -1.0, 1.0)
        if limit_extension and dof <= LIMIT_EXTENSION_MAX_DOF:
            output = np.maximum(output, 0.0)
        outputs[position] = output
    return outputs


def steady_state_gain(A, W, H, Q, max_iterations=20000, tolerance=1e-10):
    """
    Iterate the covariance recursion until the gain stops changing.

    BRIDGE's PositionKalman uses a fixed gain K, so this is precomputed here.

    @returns (K, converged, iterations)
    """
    state_count = A.shape[0]
    identity = np.eye(state_count)
    covariance = np.zeros((state_count, state_count))
    gain = np.zeros((state_count, H.shape[0]))
    for iteration in range(1, max_iterations + 1):
        predicted = A @ covariance @ A.T + W
        new_gain = predicted @ H.T @ np.linalg.inv(H @ predicted @ H.T + Q)
        covariance = (identity - new_gain @ H) @ predicted
        change = np.max(np.abs(new_gain - gain))
        gain = new_gain
        if change < tolerance:
            return gain, True, iteration
    return gain, False, max_iterations


def correlation_per_output(predicted, actual):
    """Pearson r per row. Returns None for a row with no variance."""
    values = []
    for row in range(actual.shape[0]):
        if np.std(actual[row]) == 0 or np.std(predicted[row]) == 0:
            values.append(None)
        else:
            values.append(round(float(np.corrcoef(predicted[row], actual[row])[0, 1]), 4))
    return values


# ---------------------------------------------------------------------------
# Optional KDF check
# ---------------------------------------------------------------------------

def read_kdf(kdf_path):
    """
    Read a FeedbackDecode .kdf file.

    Layout (confirmed on 2026-11-09 recordings): a 5 x float32 header
    [version, nFeatures, nKinematics, nTargets, nKalman], then float32 rows of
    [timestamp, features, kinematics, targets, kalman outputs]. Timestamps are
    NIP clock ticks (30 kHz, about 990 ticks per 33 ms frame).

    @returns dict with timestamps, features, kinematics, targets, kalman arrays (time-major).
    """
    raw = Path(kdf_path).read_bytes()
    header = np.frombuffer(raw[:20], dtype='<f4')
    feature_count, kinematic_count, target_count, kalman_count = [int(value) for value in header[1:5]]
    row_length = 1 + feature_count + kinematic_count + target_count + kalman_count
    body = np.frombuffer(raw[20:], dtype='<f4')
    if body.size % row_length != 0:
        raise SystemExit(f'{kdf_path}: size does not match the header layout, so this is not a supported KDF.')
    rows = body.reshape(-1, row_length)

    start = 1
    features = rows[:, start:start + feature_count]
    start += feature_count
    kinematics = rows[:, start:start + kinematic_count]
    start += kinematic_count
    targets = rows[:, start:start + target_count]
    start += target_count
    kalman = rows[:, start:start + kalman_count]
    return {
        'header': header,
        'timestamps': rows[:, 0],
        'features': features,
        'kinematics': kinematics,
        'targets': targets,
        'kalman': kalman,
    }


def check_kdf_matches(kdf, kalman_indices, training_features):
    """
    Confirm that the decoder's training features are columns of the KDF.

    @returns dict summarizing how many training frames were found exactly.
    """
    selected = kdf['features'][:, np.array(kalman_indices) - 1]
    sample_columns = np.linspace(0, training_features.shape[1] - 1, num=min(50, training_features.shape[1])).astype(int)
    exact_matches = 0
    for column in sample_columns:
        smallest_error = np.min(np.abs(selected - training_features[:, column]).sum(axis=1))
        if smallest_error == 0.0:
            exact_matches += 1
    return {
        'kdf_rows': int(kdf['features'].shape[0]),
        'kdf_feature_count': int(kdf['features'].shape[1]),
        'sampled_training_frames': int(len(sample_columns)),
        'exact_matches': int(exact_matches),
    }


# ---------------------------------------------------------------------------
# Panel settings (SSStruct)
# ---------------------------------------------------------------------------

def read_panel_settings(ss_struct_path, movement_dofs):
    """
    Read the FeedbackDecode panel settings that shape post-processing.

    FeedbackDecode saves its session struct (SS) as SSStruct_<session>.mat next to
    the decoder. CtrlMode is per DOF (12); LimitExt and DynFlag are single flags.

    @param ss_struct_path - SSStruct_<session>.mat, or None to use ASSUMED_PANEL.
    @param movement_dofs - 1-based KalmanMvnts, to pick each state's CtrlMode.
    @returns dict for the JSON's feedbackdecode_panel.
    @raises SystemExit if a movement is not in Position mode or dynamic thresholds are on.
    """
    if ss_struct_path is None:
        return {
            'source': 'assumed (no --ss-struct given)',
            'ctrl_mode': [ASSUMED_PANEL['ctrl_mode']] * len(movement_dofs),
            'limit_extension': ASSUMED_PANEL['limit_extension'],
            'dynamic_thresholds': ASSUMED_PANEL['dynamic_thresholds'],
        }

    import scipy.io as sio
    contents = sio.loadmat(str(ss_struct_path), squeeze_me=True, struct_as_record=False)
    if 'SS' not in contents:
        raise SystemExit(f'{ss_struct_path} has no SS struct, so it is not a FeedbackDecode SSStruct file.')
    session = contents['SS']
    for field in ('CtrlMode', 'LimitExt', 'DynFlag'):
        if field not in session._fieldnames:
            raise SystemExit(f'{ss_struct_path}: SS has no {field} field.')

    all_modes = [str(mode) for mode in np.atleast_1d(session.CtrlMode)]
    ctrl_mode = []
    for dof in movement_dofs:
        if dof > len(all_modes):
            raise SystemExit(f'{ss_struct_path}: CtrlMode has no entry for DOF {dof}.')
        ctrl_mode.append(all_modes[dof - 1])
    for dof, mode in zip(movement_dofs, ctrl_mode):
        if mode != 'Position':
            raise SystemExit(
                f"DOF {dof} uses CtrlMode '{mode}'. BRIDGE implements Position mode only; set the DOF to "
                'Position on the FeedbackDecode panel and retrain.'
            )
    dynamic_thresholds = bool(int(session.DynFlag))
    if dynamic_thresholds:
        raise SystemExit('DynFlag (dynamic thresholds) is on. BRIDGE does not implement dynamic thresholds.')
    return {
        'source': str(Path(ss_struct_path).name),
        'ctrl_mode': ctrl_mode,
        'limit_extension': bool(int(session.LimitExt)),
        'dynamic_thresholds': dynamic_thresholds,
    }


# ---------------------------------------------------------------------------
# Live parity (TaskData .kdf)
# ---------------------------------------------------------------------------

def parse_event_fields(line):
    """Split one EventParams line 'Name:SS.A=1;SS.B=[1,2];' into ('Name', {'A': '1', 'B': '[1,2]'})."""
    name, _, body = line.partition(':')
    fields = {}
    for part in body.split(';'):
        if not part.startswith('SS.') or '=' not in part:
            continue
        key, _, value = part[3:].partition('=')
        fields[key] = value
    return name, fields


def parse_index_list(text):
    """'[204,206,210]' --> [204, 206, 210]; empty or missing --> []."""
    inner = text.strip().strip('[]{}')
    if inner == '':
        return []
    return [int(round(float(item))) for item in inner.split(',') if item.strip() != '']


def same_features_up_to_offset(event_indices, kalman_indices):
    """
    True when an event's feature list is the decoder's KalmanIdxs shifted by a constant.

    EventParams numbers features differently from the .mat (on 2026-11-09 every
    index was 8 higher), so only the spacing is compared.
    """
    if len(event_indices) != len(kalman_indices) or len(event_indices) == 0:
        return False
    offsets = set(np.array(sorted(event_indices)) - np.array(sorted(kalman_indices)))
    return len(offsets) == 1


def find_decode_window(event_params_path, kalman_indices, training_kdf_name):
    """
    Find when this decoder was live, from FeedbackDecode's EventParams log.

    Each ApplyTraining event records the training .kdf it used (KDFFile) and its
    features (KalmanEMG + KEMGExtra). An event matches when its KDFFile is the
    decoder's training .kdf and its features are the decoder's (up to a constant
    numbering offset). The window runs until the next ApplyTraining.

    @param training_kdf_name - File name of the .mat's KDFTrainFile.
    @returns (start_nip_ticks, end_nip_ticks or None, matched event count).
    @raises SystemExit if no ApplyTraining event matches.
    """
    apply_events = []
    for line in Path(event_params_path).read_text(errors='replace').splitlines():
        if not line.startswith('ApplyTraining:'):
            continue
        _, fields = parse_event_fields(line)
        if 'NIPTime' not in fields:
            continue
        indices = parse_index_list(fields.get('KalmanEMG', '')) + parse_index_list(fields.get('KEMGExtra', ''))
        kdf_name = fields.get('KDFFile', '').strip().strip("'")
        apply_events.append((float(fields['NIPTime']), indices, kdf_name))

    matches = []
    for position, (_, indices, kdf_name) in enumerate(apply_events):
        same_kdf = kdf_name == training_kdf_name
        if same_kdf and same_features_up_to_offset(indices, kalman_indices):
            matches.append(position)
    if len(matches) == 0:
        raise SystemExit(
            f'{event_params_path}: no ApplyTraining event loads this decoder\'s 48 features, so its decode '
            'window is unknown. Pass --decode-start <NIP ticks> instead.'
        )
    position = matches[-1]
    start = apply_events[position][0]
    end = None
    if position + 1 < len(apply_events):
        end = apply_events[position + 1][0]
    return start, end, len(matches)


def check_live_parity(task_kdf_path, decode_start, decode_end, kalman_indices, movement_dofs,
                      A, H, K, x0, bounds, gains, thresholds, limit_extension):
    """
    Compare BRIDGE's filter and post-processing with FeedbackDecode's live output.

    TaskData .kdf rows carry the baseline-subtracted features FeedbackDecode
    decoded and, in the Kalman columns, its post-processed output per DOF.

    @returns dict summarizing the agreement, per movement and overall.
    """
    kdf = read_kdf(task_kdf_path)
    in_window = kdf['timestamps'] >= decode_start
    if decode_end is not None:
        in_window &= kdf['timestamps'] < decode_end
    frame_count = int(np.sum(in_window))
    if frame_count == 0:
        raise SystemExit(f'{task_kdf_path}: no frames between NIP {decode_start} and {decode_end}.')

    live = kdf['kalman'][in_window][:, np.array(movement_dofs) - 1].T.astype(np.float64)
    if not np.any(live):
        raise SystemExit(
            f'{task_kdf_path}: the Kalman columns are all 0 in the decode window, so it holds no decoder '
            'output. Use the session\'s TaskData_<session>.kdf (training .kdf files are recorded before '
            'the decoder exists).'
        )
    features = kdf['features'][in_window][:, np.array(kalman_indices) - 1].T.astype(np.float64)
    states = run_fixed_gain(A, H, K, features, x0, bounds)
    bridge = post_process(states[:len(movement_dofs)], movement_dofs, gains, thresholds, limit_extension)

    after_startup = slice(min(PARITY_STARTUP_FRAMES, frame_count - 1), None)
    difference = np.abs(bridge - live)
    per_movement = []
    for position, dof in enumerate(movement_dofs):
        live_row = live[position, after_startup]
        bridge_row = bridge[position, after_startup]
        r = None
        if np.std(live_row) > 0 and np.std(bridge_row) > 0:
            r = round(float(np.corrcoef(bridge_row, live_row)[0, 1]), 5)
        per_movement.append({
            'feedbackdecode_dof_1based': int(dof),
            'r': r,
            'max_difference': float(difference[position, after_startup].max()),
        })
    frame_difference = difference[:, after_startup].max(axis=0)
    return {
        'source_task_kdf': str(Path(task_kdf_path).name),
        'decode_start_nip_ticks': float(decode_start),
        'decode_end_nip_ticks': decode_end,
        'frames': frame_count,
        'startup_frames_excluded': PARITY_STARTUP_FRAMES,
        'fraction_within_1e-5': round(float(np.mean(frame_difference < 1e-5)), 4),
        'fraction_within_1e-3': round(float(np.mean(frame_difference < 1e-3)), 4),
        'max_difference': float(frame_difference.max()),
        'per_movement': per_movement,
        'note': (
            'BRIDGE fixed-gain filter with the in-filter state clip and Position-mode post-processing, '
            'run on the features FeedbackDecode decoded, against its live output. Small remaining '
            'differences cluster just after logging gaps.'
        ),
    }


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert(mat_path, out_stem, training_set_path=None, kdf_path=None, fixture_path=None,
            ss_struct_path=None, task_kdf_path=None, event_params_path=None, decode_start=None,
            dof_name_overrides=None):
    """
    Convert one FeedbackDecode decoder and write <out_stem>.json (and a test fixture if asked).

    @param ss_struct_path - SSStruct_<session>.mat for the panel settings (optional).
    @param task_kdf_path - TaskData_<session>.kdf for the live parity check (optional).
    @param event_params_path - EventParams_<session>.txt; found next to the task .kdf if omitted.
    @param decode_start - NIP ticks when the decoder went live, instead of reading EventParams.
    @returns The manifest dict that was written.
    """
    contents = load_feedbackdecode_mat(mat_path)
    train = contents['TRAIN']
    A = np.asarray(train.A, dtype=np.float64)
    W = np.asarray(train.W, dtype=np.float64)
    H = np.asarray(train.H, dtype=np.float64)
    Q = np.asarray(train.Q, dtype=np.float64)

    kalman_indices = as_int_list(contents['KalmanIdxs'])
    movement_dofs = as_int_list(contents['KalmanMvnts'])
    gains = np.atleast_2d(np.asarray(contents['KalmanGain'], dtype=np.float64))
    thresholds = np.atleast_2d(np.asarray(contents['KalmanThresh'], dtype=np.float64))
    dof_count = int(contents['NumDOF'])
    kalman_type = normalize_kalman_type(contents['KalmanType'])

    if H.shape != (len(kalman_indices), A.shape[0]):
        raise SystemExit(f'H is {H.shape} but there are {len(kalman_indices)} inputs and {A.shape[0]} states.')
    if kalman_type == 'mean' and A.shape[0] != len(movement_dofs) + 1:
        raise SystemExit(
            f'Mean decoder: expected one state per movement plus one bias state ({len(movement_dofs) + 1}), '
            f'but A is {A.shape[0]}x{A.shape[0]}.'
        )
    if kalman_type == 'standard' and A.shape[0] != len(movement_dofs):
        raise SystemExit(
            f'Standard decoder: expected one state per movement ({len(movement_dofs)}), '
            f'but A is {A.shape[0]}x{A.shape[0]}.'
        )
    if gains.shape != (len(movement_dofs), 2) or thresholds.shape != (len(movement_dofs), 2):
        raise SystemExit('KalmanGain and KalmanThresh must have one [flexion, extension] row per movement.')

    movement_names = read_movement_names(training_set_path, dof_count)
    if dof_name_overrides:
        movement_names.update(dof_name_overrides)
    panel = read_panel_settings(ss_struct_path, movement_dofs)
    x0 = initial_state(A.shape[0], kalman_type)
    bounds = bounds_arrays(gains)
    K, converged, iterations = steady_state_gain(A, W, H, Q)

    # Validation on the decoder's own training data. In-sample, so optimistic.
    training_features = np.asarray(contents['subZ'], dtype=np.float64)
    training_kinematics = np.asarray(contents['subX'], dtype=np.float64)
    movement_count = len(movement_dofs)
    active_positions = find_active_positions(training_kinematics, movement_count)
    if len(active_positions) == 0:
        raise SystemExit('No movement varies in the training kinematics (subX), so nothing was trained.')
    varying_states = run_kalman(A, W, H, Q, training_features, x0, bounds)
    fixed_gain_states = run_fixed_gain(A, H, K, training_features, x0, bounds)
    validation = {
        'note': 'In-sample: these frames were used to fit the filter, so held-out performance will be lower.',
        'frames': int(training_features.shape[1]),
        'r_time_varying_gain': correlation_per_output(varying_states[:movement_count], training_kinematics),
        'r_steady_state_gain': correlation_per_output(fixed_gain_states[:movement_count], training_kinematics),
        'states_clipped_in_filter': True,
    }

    manifest = {
        'converter': 'feedbackdecode_conversion/kalman_filter_converter.py',
        'converter_version': CONVERTER_VERSION,
        'source_mat': str(Path(mat_path).name),
        'kalman_type': kalman_type,
        'model': {
            'state_equation': 'x[t] = A x[t-1] + w,  w ~ N(0, W)',
            'observation_equation': 'z[t] = H x[t] + q,  q ~ N(0, Q)',
            'state_count': int(A.shape[0]),
            'input_count': int(H.shape[0]),
            'initial_state': x0.tolist(),
            'steady_state_gain_converged': bool(converged),
            'steady_state_gain_iterations': int(iterations),
            'state_clip': (
                'Every frame, each movement state is clipped to outputs.states[].state_bounds, '
                '[-1/gain_extension, 1/gain_flexion] (null = unbounded), as FeedbackDecode does.'
            ),
        },
        'inputs': {
            'description': (
                'Select these columns, in this order, from the 720-long FeedbackDecode feature vector '
                '(192 neural slots, then 528 EMG features). Features are produced every BaseLoopTime seconds '
                'with a KernelWidth-second window. Selection was made by Gram-Schmidt forward selection '
                '(FeedbackDecodeAux.m AutoPopGram --> gramSchmDarpa.m).'
            ),
            'channel_layout': (
                'Mirrors FeedbackDecode dependencies/genEMGMatrix.m: features 1-80 are 10 per 4-channel lead '
                '(4 single-ended, then differentials 12,13,14,23,24,34), features 81-528 are cross-lead pairs '
                'in nchoosek order. Each feature is mean(abs(x)) over KernelWidth seconds of 1 kHz Ripple LFP '
                'stream EMG in uV, minus BaselineData when ApplyBaseline is 1.'
            ),
            'channel_numbering_warning': (
                'Channel numbers are FeedbackDecode channel order. If SS.MapType.EMG was active, FeedbackDecode '
                'reordered channels with p2a before building features; confirm the mapping used for this session.'
            ),
            'features': build_input_list(kalman_indices),
        },
        'outputs': {
            'description': (
                'Kalman state in this order. Movement states are in the units of the training kinematics. '
                'Gain and threshold have one column per direction: column 1 is flexion (positive), column 2 '
                'is extension (negative), per autoSelectMvntsChsCorr_FD.m. AutoPopGram sets the gain to 1 '
                'for each direction seen in training and 0 otherwise. Only active states (trained '
                'movements) are published by BRIDGE; Standard decoders keep a state for every DOF.'
            ),
            'states': build_output_list(kalman_type, movement_dofs, movement_names, gains, thresholds, active_positions),
        },
        'feedbackdecode_panel': panel,
        'feedbackdecode_settings': {},
        'validation': validation,
    }
    for field in METADATA_FIELDS:
        if field in contents:
            manifest['feedbackdecode_settings'][field] = to_json_value(contents[field])
    manifest['feedbackdecode_settings']['BadEMGChans'] = as_int_list(contents.get('BadEMGChans', []))

    if kdf_path is not None:
        kdf = read_kdf(kdf_path)
        manifest['kdf_check'] = check_kdf_matches(kdf, kalman_indices, training_features)
        manifest['kdf_check']['source_kdf'] = str(Path(kdf_path).name)

    if task_kdf_path is not None:
        decode_end = None
        if decode_start is None:
            if event_params_path is None:
                session = Path(task_kdf_path).stem.replace('TaskData_', '')
                event_params_path = Path(task_kdf_path).with_name(f'EventParams_{session}.txt')
            if not Path(event_params_path).exists():
                raise SystemExit(
                    f'{event_params_path} not found. Put the session\'s EventParams file next to the task '
                    '.kdf, pass --event-params, or pass --decode-start <NIP ticks>.'
                )
            training_kdf_name = str(to_json_value(contents.get('KDFTrainFile', ''))).replace('\\', '/').split('/')[-1]
            decode_start, decode_end, _ = find_decode_window(event_params_path, kalman_indices, training_kdf_name)
        manifest['live_parity'] = check_live_parity(
            task_kdf_path, decode_start, decode_end, kalman_indices, movement_dofs,
            A, H, K, x0, bounds, gains, thresholds, panel['limit_extension'],
        )

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_stem.with_suffix('.json')

    # One self-describing file: the manifest plus every array needed at runtime.
    model_file = dict(manifest)
    model_file['parameters'] = {
        'A': A.tolist(),
        'W': W.tolist(),
        'H': H.tolist(),
        'Q': Q.tolist(),
        'K': K.tolist(),
        'x0': x0.tolist(),
    }
    model_file['kalman_indices_1based'] = kalman_indices
    model_file['movement_dofs_1based'] = movement_dofs
    model_file['active_dofs_1based'] = [movement_dofs[position] for position in active_positions]
    model_file['gain'] = gains.tolist()
    model_file['threshold'] = thresholds.tolist()
    model_file['baseline'] = np.asarray(contents['BaselineData'], dtype=np.float64).tolist()
    json_path.write_text(json.dumps(model_file, indent=2))

    if fixture_path is not None:
        write_fixture(fixture_path, model_file, training_features, fixed_gain_states)
    return manifest, json_path


FIXTURE_FRAMES = 200


def write_fixture(fixture_path, model_file, training_features, fixed_gain_states):
    """
    Write a parity fixture for BRIDGE's TypeScript Kalman filter.

    The states come from run_fixed_gain(), the same predict-then-correct
    recursion with the steady-state gain K that BRIDGE's PositionKalman runs,
    so the TypeScript output must match them to floating-point precision.

    @param fixture_path - Output JSON path.
    @param model_file - The converted model, exactly as written to <out_stem>.json.
    @param training_features - subZ, shaped [feature][time].
    @param fixed_gain_states - Python states for subZ, shaped [state][time].
    """
    frame_count = min(FIXTURE_FRAMES, training_features.shape[1])
    fixture = {
        'description': (
            'Generated by feedbackdecode_conversion/kalman_filter_converter.py --fixture. '
            'observations are the first training frames (subZ, already baseline-subtracted, '
            'time-major); expected_states are the Python fixed-gain filter states for them.'
        ),
        'model': model_file,
        'observations': training_features[:, :frame_count].T.tolist(),
        'expected_states': fixed_gain_states[:, :frame_count].T.tolist(),
    }
    fixture_path = Path(fixture_path)
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(json.dumps(fixture))


def print_summary(manifest, json_path):
    """Print the input and output lists so they can be read without opening the JSON."""
    print(f'Wrote {json_path}')
    print()
    model = manifest['model']
    print(f"Model: {manifest['kalman_type']} Kalman, {model['input_count']} inputs --> {model['state_count']} states")
    print()
    print('INPUTS (in decoder order)')
    print('  pos  kdf_idx(1b)  source  emg_idx  kind                      channels')
    for feature in manifest['inputs']['features']:
        if feature['source'] == 'emg':
            channels = ','.join(str(channel) for channel in feature['channels'])
            print(f"  {feature['input_position']:>3}  {feature['kdf_feature_index_1based']:>11}  emg     "
                  f"{feature['emg_feature_index_1based']:>7}  {feature['kind']:<24}  {channels}")
        else:
            print(f"  {feature['input_position']:>3}  {feature['kdf_feature_index_1based']:>11}  neural")
    print('  NOTE: ' + manifest['inputs']['channel_numbering_warning'])
    print()
    print('OUTPUTS (state order)')
    for state in manifest['outputs']['states']:
        if 'feedbackdecode_dof_1based' in state:
            activity = 'trained'
            if not state['active']:
                activity = 'not trained, not published'
            print(f"  {state['state_position']}  {state['name']:<8} DOF {state['feedbackdecode_dof_1based']:<3}"
                  f" gain={state['gain']} threshold={state['threshold']} bounds={state['state_bounds']} ({activity})")
        else:
            print(f"  {state['state_position']}  {state['name']:<8} (constant, not a movement)")
    print()
    panel = manifest['feedbackdecode_panel']
    print(f"Panel settings ({panel['source']}): CtrlMode {sorted(set(panel['ctrl_mode']))}, "
          f"LimitExt {panel['limit_extension']}, DynFlag {panel['dynamic_thresholds']}")
    print()
    validation = manifest['validation']
    print(f"Validation on {validation['frames']} training frames (in-sample):")
    print(f"  r, time-varying gain: {validation['r_time_varying_gain']}")
    print(f"  r, steady-state gain: {validation['r_steady_state_gain']}")
    if 'kdf_check' in manifest:
        check = manifest['kdf_check']
        print(f"KDF check: {check['exact_matches']}/{check['sampled_training_frames']} sampled training frames "
              f"found exactly in {check['source_kdf']}")
    if 'live_parity' in manifest:
        parity = manifest['live_parity']
        print(f"Live parity vs {parity['source_task_kdf']} ({parity['frames']} frames, first "
              f"{parity['startup_frames_excluded']} excluded): {parity['fraction_within_1e-5'] * 100:.1f}% of frames "
              f"within 1e-5, {parity['fraction_within_1e-3'] * 100:.1f}% within 1e-3, max difference "
              f"{parity['max_difference']:.3g}")
        for movement in parity['per_movement']:
            print(f"  DOF {movement['feedbackdecode_dof_1based']}: r={movement['r']} max={movement['max_difference']:.3g}")


def main():
    parser = argparse.ArgumentParser(description='Convert a FeedbackDecode Kalman decoder .mat to JSON.')
    parser.add_argument('mat', help='Trained decoder .mat (e.g. TrainingData_<session>_<start>_<end>.mat)')
    parser.add_argument('--out', help='Output path stem (default: next to the .mat, same name)')
    parser.add_argument('--training-set', help='FeedbackDecode training_set file, used to name the movements')
    parser.add_argument('--kdf', help='Training .kdf, used to confirm KalmanIdxs selects the training features')
    parser.add_argument('--ss-struct', help=(
        'SSStruct_<session>.mat saved next to the decoder: read CtrlMode, LimitExt and DynFlag from it '
        'instead of assuming Position mode, LimitExt on and DynFlag off'
    ))
    parser.add_argument('--task-kdf', help=(
        "Session's TaskData_<session>.kdf: compare BRIDGE's filter with FeedbackDecode's live output "
        '(training .kdf files hold no decoder output)'
    ))
    parser.add_argument('--event-params', help=(
        'EventParams_<session>.txt, to find when the decoder went live (default: next to --task-kdf)'
    ))
    parser.add_argument('--decode-start', type=float, help=(
        'NIP ticks when the decoder went live, instead of reading EventParams'
    ))
    parser.add_argument('--fixture', help=(
        'Also write a BRIDGE test fixture here (e.g. src/tests/fixtures/feedbackdecode_kalman_lf.json): '
        f'the model plus the first {FIXTURE_FRAMES} training frames and the Python fixed-gain states'
    ))
    arguments = parser.parse_args()

    mat_path = Path(arguments.mat)
    if arguments.out:
        out_stem = Path(arguments.out)
    else:
        out_stem = mat_path.with_suffix('')

    manifest, json_path = convert(
        mat_path, out_stem, arguments.training_set, arguments.kdf, arguments.fixture,
        arguments.ss_struct, arguments.task_kdf, arguments.event_params, arguments.decode_start,
    )
    print_summary(manifest, json_path)
    if arguments.fixture:
        print(f'Wrote test fixture {arguments.fixture}')


if __name__ == '__main__':
    main()
