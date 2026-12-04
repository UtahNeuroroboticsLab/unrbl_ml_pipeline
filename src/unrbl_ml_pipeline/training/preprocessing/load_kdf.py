"""Preprocessing step: load .kdf binary files.

Author: Leonardo M. Ferrisi
Date: 2026-10-29
"""
from __future__ import annotations

import glob as glob_mod
import logging
import os
import re
from datetime import date, datetime

import numpy as np

from ._types import KdfFile

# --- KEF trial event parsing ---

class TrialEvent:
    __slots__ = ("mvnt_mat", "targ_on_ts", "trial_ts")
    def __init__(self, targ_on_ts, trial_ts, mvnt_mat):
        self.targ_on_ts = targ_on_ts
        self.trial_ts = trial_ts
        self.mvnt_mat = mvnt_mat


def _parse_scalar(text):
    return float(re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text.strip())[0])


def _matlab_array(text):
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    rows = []
    for row in re.split(r";|\n", s):
        row = row.strip()
        if not row:
            continue
        rows.append([float(x) for x in re.split(r"[,\s]+", row) if x])
    return np.array(rows, dtype=np.float64)


def parse_kef(path):
    """Parse a sibling .kef trial/event file. Returns [] if missing."""
    if not os.path.exists(path):
        return []
    with open(path, "r", errors="ignore") as f:
        text = f.read()
    trials = []
    for chunk in re.split(r"\r?\n", text):
        if not chunk.strip():
            continue
        targ = re.search(r"SS\.TargOnTS\s*=\s*([^;]+);?", chunk)
        trial = re.search(r"SS\.TrialTS\s*=\s*([^;]+);?", chunk)
        mvnt = re.search(r"SS\.MvntMat\s*=\s*(\[[^\]]*\])", chunk)
        if targ is None or trial is None or mvnt is None:
            continue
        try:
            trials.append(TrialEvent(
                targ_on_ts=_parse_scalar(targ.group(1)),
                trial_ts=_parse_scalar(trial.group(1)),
                mvnt_mat=_matlab_array(mvnt.group(1)),
            ))
        except (ValueError, IndexError) as exc:
            logging.getLogger(__name__).warning("Skipping malformed KEF event in %s: %s", path, exc)
            continue
    return trials


def trial_id_from_kef(nip_time, trials):
    """Build per-sample trial IDs from KEF events."""
    n = nip_time.shape[0]
    ids = np.zeros(n, dtype=np.int64)
    if n == 0 or not trials:
        return ids
    for i, tr in enumerate(trials, start=1):
        mask = (nip_time >= tr.targ_on_ts) & (nip_time <= tr.trial_ts)
        ids[mask] = i
    return ids


# --- KDF binary reading ---

def read_kdf_cob(path):
    """Read a COB-variant .kdf. Returns (features [T,F], kinematics [T,K], nip_time [T])."""
    with open(path, "rb") as f:
        raw = np.fromfile(f, dtype="<f4")
    if raw.size < 3 or not np.isfinite(raw[:3]).all():
        raise ValueError(f"{path}: missing or invalid KDF header")
    if not np.equal(raw[:3], np.floor(raw[:3])).all():
        raise ValueError(f"{path}: KDF header dimensions must be integers")
    _n_nip, n_feat, n_kin = raw[0:3].astype(int)
    if _n_nip != 1 or n_feat < 1 or n_kin < 1:
        raise ValueError(f"{path}: expected one timestamp and positive feature/target dimensions")
    header_len = 3
    n_rows = 1 + n_feat + n_kin
    n_cols = (raw.size - header_len) // n_rows
    if n_cols * n_rows != raw.size - header_len:
        raise ValueError(
            f"{path}: payload size {raw.size - header_len} not a multiple of row count {n_rows}"
        )
    payload = raw[header_len:].reshape((n_rows, n_cols), order="F")
    nip_time = payload[0, :]
    features = payload[1:1 + n_feat, :].T
    kinematics = payload[1 + n_feat:, :].T
    return (
        np.ascontiguousarray(features),
        np.ascontiguousarray(kinematics),
        np.ascontiguousarray(nip_time),
    )


def load_one_kdf(path, kinematic_column_indices=None, kdf_format="cob"):

    """Load a single .kdf file into a KdfFile."""
    features, kinematics, nip_time = read_kdf(path, kdf_format)
    if kinematic_column_indices is not None:
        kinematics = kinematics[:, kinematic_column_indices]
    return KdfFile(path=path, features=features, kinematics=kinematics, nip_time=nip_time)


def find_kdf_files(glob_pattern, base_dir=None):
    """Resolve one pattern or a list of required patterns into unique KDF paths."""
    if isinstance(glob_pattern, list):
        paths = set()
        for pattern in glob_pattern:
            matches = find_kdf_files(pattern, base_dir)
            if not matches:
                raise FileNotFoundError(f"No KDF matched {pattern!r} in {base_dir or os.curdir}")
            paths.update(matches)
        return sorted(paths)
    if base_dir is not None and not os.path.isabs(glob_pattern):
        glob_pattern = os.path.join(glob_mod.escape(os.fspath(base_dir)), glob_pattern)
    raw = glob_mod.glob(glob_pattern, recursive=True)
    return sorted(p for p in raw if os.path.isfile(p) and p.lower().endswith(".kdf"))


# --- Step entry point ---

def recording_date(path):
    """Return the date in a trainKDF timestamp, including prefixed filenames."""
    match = re.search(r"trainKDF_(\d{8}-\d{6})(?=\.kdf$)", os.path.basename(path), re.IGNORECASE)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d-%H%M%S").date()
        except ValueError:
            pass
    return None


def _date_bound(value, key):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"data.{key} must use YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"data.{key} is not a valid date: {value}") from exc

def run(state, config):
    """Load all .kdf files matching the configured glob pattern.

    Config keys used:
        data.kdf_glob       — glob pattern for .kdf files
        data.base_dir       — base directory (optional)
        data.kinematic_column_indices — column selection (optional)
    """
    data_cfg = config.get("data", {})
    kdf_glob = data_cfg.get("kdf_glob", "**/*.kdf")
    base_dir = data_cfg.get("base_dir", None)
    kin_cols = data_cfg.get("kinematic_column_indices", None)
    start = _date_bound(data_cfg.get("date_from"), "date_from")
    end = _date_bound(data_cfg.get("date_to"), "date_to")
    if start and end and start > end:
        raise ValueError("data.date_from must be on or before data.date_to")

    paths = find_kdf_files(kdf_glob, base_dir=base_dir)
    if not paths:
        raise FileNotFoundError(
            f"No .kdf files matched pattern '{kdf_glob}'."
        )

    files = []
    for p in paths:
        day = recording_date(p)
        record = {"path": os.path.abspath(p), "recording_date": day.isoformat() if day else None,
                  "status": "loaded", "reason": None, "score": None, "splits": []}
        state.selection_report.append(record)
        if (start or end) and day is None:
            record.update(status="excluded", reason="Missing or invalid recording timestamp")
            if state.progress is not None:
                state.progress.file(p, config, decision="SKIP", reason=record["reason"])
            continue
        if (start and day < start) or (end and day > end):
            record.update(status="excluded", reason="Outside recording-date range")
            if state.progress is not None:
                state.progress.file(p, config, decision="SKIP", reason=record["reason"])
            continue
        try:
            f = load_one_kdf(p, kinematic_column_indices=kin_cols, kdf_format=data_cfg.get("kdf_format", "cob"))
            if not len(f.features) or not np.isfinite(f.features).all() or not np.isfinite(f.kinematics).all():
                raise ValueError("Empty recording or non-finite features/targets")
            files.append(f)
        except (OSError, ValueError, IndexError) as e:
            state.rejected.append((p, str(e)))
            record.update(status="load_error", reason=str(e))
            if state.progress is not None:
                state.progress.file(p, config, decision="SKIP", reason=f"failed to parse ({e})")

    if not files:
        raise ValueError("No usable KDF files remain after date filtering and loading; inspect dates and KDF contents.")
    from ._timing import apply_timing_policy
    files = apply_timing_policy(files, state, config)
    if not files:
        raise ValueError('No usable KDF recordings remain after timestamp validation; '
                         'use --allow-missing-timestamps with an estimated or explicit --sample-interval')
    dimensions = {(f.features.shape[1], f.kinematics.shape[1]) for f in files}
    if len(dimensions) != 1:
        raise ValueError(f"Incompatible KDF feature/target dimensions: {sorted(dimensions)}")
    expected = data_cfg.get("num_raw_features")
    if expected is not None and files[0].features.shape[1] != expected:
        raise ValueError(f"Expected {expected} features, found {files[0].features.shape[1]}")
    
    # Optional column selection, applied after the raw-width check so num_raw_features
    # still describes the file. "emg" = columns 192..719 of a 720-feature KDF (the 528
    # FeedbackDecode EMG features BRIDGE streams); "a:b" is inclusive; or an explicit list.
    feature_cols = data_cfg.get("feature_column_indices")
    if feature_cols is not None:
        from .select_features import candidates
        cols = candidates(feature_cols, files[0].features.shape[1])
        for f in files:
            f.features = np.ascontiguousarray(f.features[:, cols])

    names = data_cfg.get("dof_names")
    if names is not None and len(names) != files[0].kinematics.shape[1]:
        raise ValueError("data.dof_names must match the selected kinematic columns")

    state.files = files
    return state


def read_kdf(path, kdf_format='auto'):
    """Validate the COB (3 fields) or five-section format without guessing ties."""
    if kdf_format == 'cob':
        return read_kdf_cob(path)
    if kdf_format not in ('auto', 'five_section'):
        raise ValueError('data.kdf_format must be auto, cob, or five_section')
    raw = np.fromfile(path, dtype='<f4')
    valid = []
    for n in (3, 5):
        header = raw[:n]
        if len(header) != n or not np.isfinite(header).all() or not np.equal(header, np.floor(header)).all():
            continue
        h = header.astype(int)
        if h[0] != 1 or min(h[1:3]) < 1 or min(h) < 0:
            continue
        rows = int(h.sum())
        if len(raw) > n and (len(raw)-n) % rows == 0:
            valid.append(n)
    if kdf_format == 'five_section':
        valid = [n for n in valid if n == 5]
    if len(valid) != 1:
        raise ValueError('Invalid or ambiguous KDF layout; specify data.kdf_format explicitly')
    if valid[0] == 3:
        return read_kdf_cob(path)
    h = raw[:5].astype(int)
    values = raw[5:].reshape(-1, int(h.sum()))
    return (values[:, 1:1+h[1]].copy(), values[:, 1+h[1]:1+h[1]+h[2]].copy(), values[:, 0].copy())
