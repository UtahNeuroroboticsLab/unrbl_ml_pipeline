# feedbackdecode_conversion/gram_schmidt_selector.py
# ----------------------------
# Author: Leonardo M. Ferrisi
# Date: 2026-12-04
# Version: 1.0
# Description: Python port of FeedbackDecode's Gram-Schmidt feature selection
# (the "AutoPopGram" case in FeedbackDecodeAux.m). Reads a training .kdf and its
# .kef, and writes one JSON listing the selected features, ready for the BRIDGE
# Feature Selector and for FeedbackDecode's KalmanEMG / KEMGExtra fields.
#
# Pipeline, mirroring the MATLAB step by step (file names in the FeedbackDecode
# dependencies folder):
#   1. parseTrainingData_RandTrials.m: keep frames from each trial's TargOnTS to
#      TrialTS (first trial of each block dropped for sequential trials).
#   2. autoSelectMvntsChsCorr_FD.m: one lag in -20..20 frames that maximizes the
#      mean |correlation| between movement directions and features (bad features
#      excluded); features are circularly shifted by it.
#   3. corrChanSelZeroMeanDarpa.m: prescreen features with |r| >= 0.3 against any
#      movement direction (mean-centered), in per-direction rank order.
#   4. gramSchmDarpa.m: forward Gram-Schmidt selection over all movements at
#      once (sepMvts = 0), up to maxChans features.
#   5. FeedbackDecodeAux.m: sort the selection and remove bad features.
#
# Count: FeedbackDecode's AutoPopGram hard-codes maxChans = 48. Like its Stepwise
# path, --fraction f sets maxChans = floor(f * 720); without it, 48 is used, so
# the default reproduces AutoPopGram exactly.
#
# Usage:
#   python gram_schmidt_selector.py TrainingData_<session>_<start>.kdf
#   python gram_schmidt_selector.py <training>.kdf --fraction 0.1 --bad-idxs 1,16,28
#   python gram_schmidt_selector.py <training>.kdf --check-mat TrainingData_<session>_<start>_<end>.mat
#
# Requirements: numpy (scipy only for --check-mat)

import argparse
import json
import re
from pathlib import Path

import numpy as np

from kalman_filter_converter import (
    NEURAL_FEATURE_COUNT,
    describe_emg_feature,
    load_feedbackdecode_mat,
    read_kdf,
)

SELECTOR_VERSION = 1

# FeedbackDecode's feature vector: 192 neural slots, then 528 EMG features.
TOTAL_FEATURE_COUNT = 720
# AutoPopGram: SS.maxchans = 48 (FeedbackDecodeAux.m).
FEEDBACKDECODE_MAX_CHANS = 48
# autoSelectMvntsChsCorr_FD.m: Lag = (-20:20).
LAG_RANGE = range(-20, 21)
# gramSchmDarpa.m: corrKineThresh default.
PRESCREEN_THRESHOLD = 0.3
# FeedbackDecode panel numbering: KalmanEMG = (Idxs - 192) + 200 (FeedbackDecodeAux.m).
PANEL_EMG_OFFSET = 200
# KalmanEMG holds the first 80 EMG features (single-ended and within-lead); KEMGExtra the rest.
PANEL_KALMAN_EMG_LAST_INDEX = 272


# ---------------------------------------------------------------------------
# Training data (parseKEF.m, isRandTrials.m, parseTrainingData_RandTrials.m)
# ---------------------------------------------------------------------------

def parse_kef(kef_path):
    """
    Read the trials from a .kef file (parseKEF.m).

    Each line is MATLAB like 'SS.TargOnTS=...;SS.TrialTS=...;SS.MvntMat=[...;...;];'.
    Lines missing any of the three fields are dropped, as in parseKEF.m.

    @returns list of dicts with TargOnTS, TrialTS (NIP ticks) and MvntMat (12 x 4).
    """
    trials = []
    # Read bytes: read_text() would turn '\r\n' into '\n' before the split.
    text = Path(kef_path).read_bytes().decode('utf-8', errors='replace')
    for line in text.split('\r\n'):
        target_on = re.search(r'SS\.TargOnTS=([-\d.eE+]+);', line)
        trial_end = re.search(r'SS\.TrialTS=([-\d.eE+]+);', line)
        movement = re.search(r'SS\.MvntMat=\[(.*?)\];', line)
        if target_on is None or trial_end is None or movement is None:
            continue
        rows = []
        for row in movement.group(1).split(';'):
            values = [float(value) for value in row.split(',') if value.strip() != '']
            if len(values) > 0:
                rows.append(values)
        trials.append({
            'TargOnTS': float(target_on.group(1)),
            'TrialTS': float(trial_end.group(1)),
            'MvntMat': np.array(rows),
        })
    return trials


def is_rand_trials(trials):
    """
    True when identical movements are not in consecutive blocks (isRandTrials.m).
    """
    remaining = list(range(len(trials)))
    all_sequential = True
    while len(remaining) > 0:
        reference = trials[remaining[0]]['MvntMat']
        same = [index for index in remaining if np.array_equal(trials[index]['MvntMat'], reference)]
        if not np.all(np.diff(same) == 1):
            all_sequential = False
        remaining = [index for index in remaining if index not in same]
    return not all_sequential


def parse_training_data(kef_path, kdf_path):
    """
    Training kinematics and features from the trial windows (parseTrainingData_RandTrials.m).

    Default arguments as AutoPopGram calls it: all 12 DOFs, both directions, all
    720 features, no lag. Reproduces the MATLAB truncation exactly, which drops
    the final kept frame (subX(:, curSubInd(2):end) = []).

    @returns (X 12 x N kinematics, Z 720 x N baseline-subtracted features, trial count used).
    """
    kdf = read_kdf(kdf_path)
    kinematics = kdf['kinematics'].T.astype(np.float64)   # 12 x frames
    features = kdf['features'].T.astype(np.float64)       # 720 x frames
    times = kdf['timestamps'].astype(np.float64)
    trials = parse_kef(kef_path)

    if len(trials) == 0:
        return kinematics, features, 0

    random_trials = is_rand_trials(trials)
    kept_columns = []
    used_trials = 0
    last_movement = np.zeros((12, 4))
    for trial in trials:
        movement = trial['MvntMat']
        moving = np.nonzero(movement[:, 0])[0]
        has_movement = len(moving) > 0
        if random_trials:
            keep = has_movement
        else:
            same_as_last = movement.shape == last_movement.shape and np.array_equal(movement, last_movement)
            keep = has_movement and same_as_last
        if keep:
            # KalmanMvnts = 1:12 and KalmanGain = ones(12, 2): every DOF and direction qualifies.
            in_window = (times >= trial['TargOnTS']) & (times <= trial['TrialTS'])
            kept_columns.append(np.nonzero(in_window)[0])
            used_trials += 1
        last_movement = movement

    if used_trials == 0:
        return kinematics, features, 0

    columns = np.concatenate(kept_columns)
    # MATLAB deletes from curSubInd(2) (the last filled column) to the end.
    columns = columns[:-1]
    return kinematics[:, columns], features[:, columns], used_trials


# ---------------------------------------------------------------------------
# Lag alignment (autoSelectMvntsChsCorr_FD.m)
# ---------------------------------------------------------------------------

def best_lag(X, Z, bad_indices_1based):
    """
    The lag in -20..20 maximizing mean |correlation| between movement directions and features.

    X is split into positive and negative parts (24 rows). Correlation uses
    uncentered dot products, as in the MATLAB. Bad features are set to NaN and
    NaNs are left out of the mean.

    @returns (lag, Z circularly shifted by it).
    """
    positive = np.where(X > 0, X, 0.0)
    negative = np.where(X < 0, X, 0.0)
    directions = np.vstack([positive, negative])
    bad_columns = np.array(bad_indices_1based, dtype=int) - 1

    with np.errstate(divide='ignore', invalid='ignore'):
        denominator = np.outer(np.sqrt(np.sum(directions ** 2, axis=1)), np.sqrt(np.sum(Z ** 2, axis=1)))
        best_mean = -np.inf
        chosen = 0
        for lag in LAG_RANGE:
            shifted = np.roll(Z, lag, axis=1)
            correlation = (directions @ shifted.T) / denominator
            if len(bad_columns) > 0:
                correlation[:, bad_columns] = np.nan
            mean_abs = np.nanmean(np.abs(correlation))
            # max() keeps the first maximum.
            if mean_abs > best_mean:
                best_mean = mean_abs
                chosen = lag
    return chosen, np.roll(Z, chosen, axis=1)


# ---------------------------------------------------------------------------
# Prescreen (corrChanSelZeroMeanDarpa.m, windowType 'all', no stopping criterion)
# ---------------------------------------------------------------------------

def correlation_prescreen(X, Z, threshold=PRESCREEN_THRESHOLD):
    """
    Features with |r| >= threshold against any movement direction, in add order.

    Each DOF's positive and negative parts become separate positive rows. The
    order is every qualifying feature for the first direction (highest |r|
    first), then new ones for the next direction, and so on.

    @returns list of 0-based feature indices.
    """
    centered_Z = Z - Z.mean(axis=1, keepdims=True)
    rows = []
    for dof in range(X.shape[0]):
        positive = X[dof] > 0
        if np.any(positive):
            rows.append(np.where(positive, X[dof], 0.0))
        negative = X[dof] < 0
        if np.any(negative):
            rows.append(np.where(negative, np.abs(X[dof]), 0.0))
    if len(rows) == 0:
        return []
    directions = np.array(rows)
    directions = directions - directions.mean(axis=1, keepdims=True)

    with np.errstate(divide='ignore', invalid='ignore'):
        norms = np.outer(np.sqrt(np.sum(centered_Z ** 2, axis=1)), np.sqrt(np.sum(directions ** 2, axis=1)))
        correlation = np.abs((centered_Z @ directions.T) / norms)
    correlation[np.isnan(correlation)] = 0.0
    correlation[correlation < threshold] = 0.0

    order = []
    for column in range(correlation.shape[1]):
        # MATLAB sort(..., 'descend') is stable.
        ranked = np.argsort(-correlation[:, column], kind='stable')
        for feature in ranked:
            if correlation[feature, column] != 0 and feature not in order:
                order.append(int(feature))
    return order


# ---------------------------------------------------------------------------
# Forward selection (gramSchmDarpa.m, sepMvts = 0, stopCrit 'none')
# ---------------------------------------------------------------------------

def gram_schmidt_select(X, Z, max_chans, threshold=PRESCREEN_THRESHOLD):
    """
    Forward Gram-Schmidt selection of features over all movements at once.

    Each step picks the remaining feature most correlated (in absolute value)
    with any movement's residual, removes its contribution from the residual,
    and orthogonalizes the other features against it.

    @param X - 12 x N kinematics (all DOFs; untrained DOFs are constant and drop out).
    @param Z - 720 x N lag-aligned features.
    @param max_chans - Maximum number of features to select.
    @returns (selection in pick order as 0-based feature indices, prescreened candidates).
    """
    candidates = correlation_prescreen(X, Z, threshold)
    if len(candidates) == 0 or max_chans <= 0:
        return [], candidates

    full_X = X - X.mean(axis=1, keepdims=True)
    full_Z = Z[candidates, :]
    full_Z = full_Z - full_Z.mean(axis=1, keepdims=True)
    full_Z[np.isnan(full_Z)] = 0.0

    with np.errstate(divide='ignore', invalid='ignore'):
        mu = np.zeros_like(full_X)
        actives = []
        new_Z = full_Z / np.sqrt(np.sum(full_Z ** 2, axis=1, keepdims=True))
        for step in range(min(max_chans, len(candidates))):
            residual = full_X - mu
            residual_norm = residual / np.sqrt(np.sum(residual ** 2, axis=1, keepdims=True))

            correlations = new_Z @ residual_norm.T
            correlations[np.isnan(correlations)] = 0.0
            # sort(abs(corrs(:)), 'descend') is column-major and stable; ind2sub gives the feature row.
            flat = np.abs(correlations).ravel(order='F')
            ranked = np.argsort(-flat, kind='stable')
            feature_rows = np.unravel_index(ranked, correlations.shape, order='F')[0]
            pick = next(int(row) for row in feature_rows if int(row) not in actives)
            actives.append(pick)

            chosen = new_Z[pick, :]
            # w = resid / newZ(ind,:) : least-squares weight per movement row.
            weight = (residual @ chosen) / (chosen @ chosen)
            mu = mu + np.outer(weight, chosen)

            # w = newZ / temp; newZ = newZ - w * temp; then renormalize.
            projection = (new_Z @ chosen) / (chosen @ chosen)
            new_Z = new_Z - np.outer(projection, chosen)
            new_Z = new_Z / np.sqrt(np.sum(new_Z ** 2, axis=1, keepdims=True))
            new_Z[actives[step], :] = 0.0

    return [candidates[position] for position in actives], candidates


# ---------------------------------------------------------------------------
# Selection (FeedbackDecodeAux.m, AutoPopGram)
# ---------------------------------------------------------------------------

def max_chans_from_fraction(fraction):
    """maxChans for a 0-1 fraction of FeedbackDecode's 720 features (floor, as in its Stepwise path)."""
    if fraction is None:
        return FEEDBACKDECODE_MAX_CHANS
    if not 0.0 < fraction <= 1.0:
        raise SystemExit(f'--fraction must be above 0 and at most 1, received {fraction}.')
    return int(np.floor(fraction * TOTAL_FEATURE_COUNT))


def select_features(kdf_path, kef_path, max_chans, bad_indices_1based):
    """
    Run AutoPopGram's selection on one training .kdf / .kef pair.

    @returns dict with the selection and the intermediate values worth recording.
    """
    X, Z, used_trials = parse_training_data(kef_path, kdf_path)
    if X.shape[1] == 0:
        raise SystemExit(f'{kdf_path}: no training frames inside the .kef trial windows.')
    if Z.shape[0] != TOTAL_FEATURE_COUNT:
        raise SystemExit(f'{kdf_path}: expected {TOTAL_FEATURE_COUNT} features per frame, found {Z.shape[0]}.')

    lag, shifted = best_lag(X, Z, bad_indices_1based)
    picked, candidates = gram_schmidt_select(X, shifted, max_chans)

    selected = sorted(set(index + 1 for index in picked))                     # unique(cell2mat(IdxsCell))
    selected = [index for index in selected if index not in set(bad_indices_1based)]   # setdiff(Idxs, BadKalmanIdxs)

    movement_directions = np.column_stack([np.any(X > 0, axis=1), np.any(X < 0, axis=1)])
    trained_dofs = [int(dof) + 1 for dof in np.nonzero(movement_directions.any(axis=1))[0]]
    return {
        'frames': int(X.shape[1]),
        'trials_used': used_trials,
        'max_lag_frames': int(lag),
        'prescreened_count': len(candidates),
        'pick_order_kdf_1based': [index + 1 for index in picked],
        'selected_kdf_1based': selected,
        'trained_dofs_1based': trained_dofs,
        'kalman_gain': movement_directions[[dof - 1 for dof in trained_dofs]].astype(int).tolist(),
    }


def build_manifest(result, kdf_path, kef_path, fraction, max_chans, bad_indices_1based):
    """The JSON written for BRIDGE and for FeedbackDecode's panel fields."""
    selected = result['selected_kdf_1based']
    neural = [index for index in selected if index <= NEURAL_FEATURE_COUNT]
    emg_0based = [index - NEURAL_FEATURE_COUNT - 1 for index in selected if index > NEURAL_FEATURE_COUNT]
    panel_kalman_emg = [index - NEURAL_FEATURE_COUNT + PANEL_EMG_OFFSET
                        for index in selected if NEURAL_FEATURE_COUNT < index <= PANEL_KALMAN_EMG_LAST_INDEX]
    panel_extra = [index - NEURAL_FEATURE_COUNT + PANEL_EMG_OFFSET
                   for index in selected if index > PANEL_KALMAN_EMG_LAST_INDEX]
    features = []
    for index in selected:
        if index > NEURAL_FEATURE_COUNT:
            entry = describe_emg_feature(index - NEURAL_FEATURE_COUNT)
            entry['kdf_feature_index_1based'] = index
            features.append(entry)
    return {
        'tool': 'gram_schmidt_selector.py',
        'selector_version': SELECTOR_VERSION,
        'feature_layout': 'feedbackdecode-528',
        'method': (
            "FeedbackDecode AutoPopGram: trial windows (parseTrainingData_RandTrials), best lag in -20..20 "
            "(autoSelectMvntsChsCorr_FD), |r| >= 0.3 prescreen (corrChanSelZeroMeanDarpa), forward "
            "Gram-Schmidt over all movements (gramSchmDarpa, sepMvts 0), then sorted with bad features removed."
        ),
        'source_kdf': Path(kdf_path).name,
        'source_kef': Path(kef_path).name,
        'fraction': fraction,
        'max_chans': max_chans,
        'prescreen_threshold': PRESCREEN_THRESHOLD,
        'bad_kdf_indices_1based': sorted(bad_indices_1based),
        'frames': result['frames'],
        'trials_used': result['trials_used'],
        'max_lag_frames': result['max_lag_frames'],
        'prescreened_count': result['prescreened_count'],
        'pick_order_kdf_1based': result['pick_order_kdf_1based'],
        'selected_kdf_indices_1based': selected,
        'emg_feature_indices_0based': emg_0based,
        'neural_indices_selected': neural,
        'features': features,
        'feedbackdecode_panel': {
            'note': 'Values in FeedbackDecode panel numbering (EMG feature + 200), as AutoPop sends them to LabVIEW.',
            'KalmanEMG': panel_kalman_emg,
            'KEMGExtra': panel_extra,
            'KalmanMvnts': result['trained_dofs_1based'],
            'KalmanGain': result['kalman_gain'],
            'Lag': result['max_lag_frames'],
        },
    }


def compare_with_mat(manifest, mat_path):
    """Compare the selection with a FeedbackDecode decoder's KalmanIdxs."""
    contents = load_feedbackdecode_mat(mat_path)
    expected = sorted(int(index) for index in np.atleast_1d(contents['KalmanIdxs']))
    ours = manifest['selected_kdf_indices_1based']
    mat_lag = None
    if 'Lag' in contents:
        mat_lag = int(np.round(float(np.squeeze(contents['Lag']))))
    return {
        'source_mat': Path(mat_path).name,
        'identical': ours == expected,
        'mat_count': len(expected),
        'ours_count': len(ours),
        'only_in_mat': sorted(set(expected) - set(ours)),
        'only_in_ours': sorted(set(ours) - set(expected)),
        'mat_lag': mat_lag,
    }


def parse_bad_indices(text):
    """'1,16,28' --> [1, 16, 28] (1-based indices into FeedbackDecode's 720 features)."""
    if text is None or text.strip() == '':
        return []
    values = [int(item) for item in re.split(r'[,\s]+', text.strip()) if item != '']
    for value in values:
        if not 1 <= value <= TOTAL_FEATURE_COUNT:
            raise SystemExit(f'--bad-idxs: {value} is outside 1-{TOTAL_FEATURE_COUNT}.')
    return values


def main():
    parser = argparse.ArgumentParser(description="FeedbackDecode Gram-Schmidt feature selection (AutoPopGram), in Python")
    parser.add_argument('kdf', help='Training .kdf (TrainingData_<session>_<start>.kdf)')
    parser.add_argument('--kef', help='Matching .kef (default: same name as the .kdf, .kef)')
    parser.add_argument('--fraction', type=float, help=(
        'Fraction of the 720 features to select at most: maxChans = floor(fraction x 720). '
        f'Default: FeedbackDecode\'s {FEEDBACKDECODE_MAX_CHANS} (about 0.0667)'
    ))
    parser.add_argument('--bad-idxs', help='Comma-separated 1-based feature indices to exclude (FeedbackDecode BadKalmanIdxs)')
    parser.add_argument('--out', help='Output path stem (default: next to the .kdf, <name>_gram_schmidt)')
    parser.add_argument('--check-mat', help='Decoder .mat trained on this .kdf: compare with its KalmanIdxs')
    arguments = parser.parse_args()

    kdf_path = Path(arguments.kdf)
    if arguments.kef:
        kef_path = Path(arguments.kef)
    else:
        kef_path = kdf_path.with_suffix('.kef')
    if not kef_path.exists():
        raise SystemExit(f'{kef_path} not found. Pass --kef.')
    bad = parse_bad_indices(arguments.bad_idxs)
    max_chans = max_chans_from_fraction(arguments.fraction)

    result = select_features(kdf_path, kef_path, max_chans, bad)
    manifest = build_manifest(result, kdf_path, kef_path, arguments.fraction, max_chans, bad)
    if arguments.check_mat:
        manifest['mat_check'] = compare_with_mat(manifest, arguments.check_mat)

    if arguments.out:
        out_path = Path(arguments.out).with_suffix('.json')
    else:
        out_path = kdf_path.with_name(kdf_path.stem + '_gram_schmidt.json')
    out_path.write_text(json.dumps(manifest, indent=2))

    print(f'Wrote {out_path}')
    print(f"Frames {manifest['frames']} from {manifest['trials_used']} trials; lag {manifest['max_lag_frames']} frames; "
          f"{manifest['prescreened_count']} features passed the |r| >= {PRESCREEN_THRESHOLD} prescreen")
    print(f"Selected {len(manifest['selected_kdf_indices_1based'])} of at most {max_chans}: "
          f"{manifest['selected_kdf_indices_1based']}")
    if manifest['neural_indices_selected']:
        print(f"WARNING: neural features selected {manifest['neural_indices_selected']}; BRIDGE streams EMG only.")
    if 'mat_check' in manifest:
        check = manifest['mat_check']
        if check['identical']:
            print(f"Matches {check['source_mat']} KalmanIdxs exactly ({check['mat_count']} features).")
        else:
            print(f"Differs from {check['source_mat']}: only in .mat {check['only_in_mat']}, only here {check['only_in_ours']}")
        print(f"Lag: here {manifest['max_lag_frames']}, .mat {check['mat_lag']}")


if __name__ == '__main__':
    main()
