"""
common_space.py: the Common Montage Space (CMS), a feature space any EEG + fNIRS
dataset with standard 10-20 electrodes and prefrontal fNIRS can supply.

The served model is tied to TU Berlin's exact montage (30 electrodes, 36 optode
pairs), so a dataset recorded with another cap cannot be projected onto it
without inventing channels. The CMS keeps only what is comparable across
datasets:

  EEG   14 scalp electrodes present in both TU Berlin and Stroop, re-referenced
        to their common average (removes the datasets' different references).
        252 features = 14 x (5 bands + engagement) x (mean, std, slope).
  fNIRS one prefrontal region: HbO and HbR averaged over the dataset's
        prefrontal channels. 26 features = 2 x 13 statistics.

This module is the ONLY implementation of the CMS. TU Berlin training
(cross_dataset/build_cms_features.py), the offline Stroop test and the live
website path (ingestion/pipeline.py) all call it, so a window is computed the
same way everywhere. The per-window maths (eeg_features, fnirs_features, the
band-pass filter) are imported unchanged from backend/mat_extractor.py.

See docs/CROSS_DATASET_INSTRUCTIONS.md for the design and its assumptions.
"""

from __future__ import annotations

import os
import sys
from math import gcd

import numpy as np
from scipy.signal import resample_poly

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND = os.path.join(_ROOT, "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from mat_extractor import bandpass, eeg_features, fnirs_features   # noqa: E402

# ── Definition ──────────────────────────────────────────────────────────────

CMS_VERSION = 1
CMS_EEG_CHANNELS = ["Fp1", "Fp2", "T7", "C3", "Cz", "C4", "T8",
                    "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CMS_FNIRS_REGIONS = ["PFC"]
EEG_FS = 200.0
FNIRS_FS = 10.0
EEG_BAND = (0.5, 45.0)
FNIRS_BAND = (0.01, 0.1)
WINDOW_SEC = 10.0
STRIDE_SEC = 5.0
FNIRS_BASELINE_SEC = 5.0          # mean of the 5 s before each window is subtracted

_BANDS = ["delta", "theta", "alpha", "beta", "gamma", "engage"]
_EEG_STATS = ["mean", "std", "slope"]
_FN_STATS = ["mean", "std", "max", "min", "ptp", "skew", "kurt",
             "slope", "early", "late", "delta", "power", "auc"]


def cms_eeg_columns():
    # Same order eeg_features() emits: per channel, stats-major then bands.
    return [f"eeg_{ch}_{b}_{s}" for ch in CMS_EEG_CHANNELS for s in _EEG_STATS for b in _BANDS]


def cms_fnirs_columns():
    # fnirs_features() on a (T, 2) array [HbO, HbR] emits 13 HbO stats then 13 HbR stats.
    return [f"{chrom}_{reg}_{s}" for reg in CMS_FNIRS_REGIONS for chrom in ("hbo", "hbr") for s in _FN_STATS]


def cms_columns():
    return cms_eeg_columns() + cms_fnirs_columns()


class CMSError(ValueError):
    """The recording cannot supply the Common Montage Space. `detail` says why."""

    def __init__(self, message, detail=None):
        super().__init__(message)
        self.detail = detail or {}


# ── Signal-level steps ──────────────────────────────────────────────────────

def _key(name):
    return str(name).strip().lower().replace(" ", "")


def select_and_reference_eeg(eeg, channel_names):
    """(samples, ch) -> (samples, 14) in CMS order, re-referenced to their common average.

    Matching is by electrode name, case-insensitive. Any missing electrode is an
    error: the CMS never fills a channel the recording does not contain.
    """
    index = {_key(n): i for i, n in enumerate(channel_names)}
    missing = [ch for ch in CMS_EEG_CHANNELS if _key(ch) not in index]
    if missing:
        raise CMSError(
            f"{len(missing)} of the {len(CMS_EEG_CHANNELS)} common EEG electrodes are missing.",
            {"missing_eeg_electrodes": missing, "required": CMS_EEG_CHANNELS},
        )
    sel = np.asarray(eeg, dtype=np.float64)[:, [index[_key(ch)] for ch in CMS_EEG_CHANNELS]]
    sel = np.nan_to_num(sel)
    return sel - sel.mean(axis=1, keepdims=True)


def prefrontal_indices(fnirs_channel_names=None, rule="all"):
    """Indices of prefrontal fNIRS channels.

    rule="all"      every channel is prefrontal (datasets whose whole montage is frontal, e.g. Stroop)
    rule="prefix"   channel names starting with AF / AFp / AFF / Fp (TU Berlin's 10-5 optode labels)
    rule=[names]    an explicit list of channel names from the dataset profile
    """
    if rule == "all":
        if fnirs_channel_names is None:
            return None
        return list(range(len(fnirs_channel_names)))
    names = [str(n) for n in (fnirs_channel_names or [])]
    if rule == "prefix":
        idx = [i for i, n in enumerate(names) if n.upper().startswith(("AF", "FP"))]
    else:
        wanted = {_key(n) for n in rule}
        idx = [i for i, n in enumerate(names) if _key(n) in wanted]
    if not idx:
        raise CMSError("No prefrontal fNIRS channels could be identified.",
                       {"rule": rule, "channels": names[:50]})
    return idx


def prefrontal_mean(hbo, hbr, idx=None):
    """Average HbO and HbR over the prefrontal channels -> (samples, 2) [HbO, HbR]."""
    hbo = np.asarray(hbo, dtype=np.float64)
    hbr = np.asarray(hbr, dtype=np.float64)
    if idx is not None:
        hbo, hbr = hbo[:, idx], hbr[:, idx]
    return np.stack([np.nanmean(hbo, axis=1), np.nanmean(hbr, axis=1)], axis=1)


def resample(x, fs_in, fs_out):
    """Polyphase resampling (anti-aliased) along axis 0. No-op when rates match."""
    fs_in, fs_out = float(fs_in), float(fs_out)
    if abs(fs_in - fs_out) < 1e-9:
        return np.asarray(x, dtype=np.float64)
    a, b = int(round(fs_out * 1000)), int(round(fs_in * 1000))
    g = gcd(a, b)
    return resample_poly(np.asarray(x, dtype=np.float64), a // g, b // g, axis=0)


def prepare_signals(eeg, eeg_channels, eeg_fs, hbo, hbr, fnirs_fs, fnirs_channels=None, prefrontal_rule="all"):
    """Raw recording -> (eeg_cms @200 Hz, fnirs_pfc @10 Hz), filtered on the continuous signal."""
    e = select_and_reference_eeg(eeg, eeg_channels)
    e = bandpass(resample(e, eeg_fs, EEG_FS), EEG_BAND[0], EEG_BAND[1], EEG_FS)
    idx = prefrontal_indices(fnirs_channels if fnirs_channels is not None else
                             [f"ch{i}" for i in range(np.asarray(hbo).shape[1])], prefrontal_rule)
    f = prefrontal_mean(hbo, hbr, idx)
    f = np.nan_to_num(f)
    f = bandpass(resample(f, fnirs_fs, FNIRS_FS), FNIRS_BAND[0], FNIRS_BAND[1], FNIRS_FS)
    return e, f


# ── Windowing + features ────────────────────────────────────────────────────

def windows_per_block(block_sec, window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC):
    return int(np.floor((block_sec - window_sec) / stride_sec + 1e-9)) + 1 if block_sec >= window_sec else 0


def window_features(eeg_cms, fnirs_pfc, eeg_start_sec, fnirs_start_sec):
    """Features of one 10 s window, or None if it does not fit inside the recording."""
    es = int(round(eeg_start_sec * EEG_FS)); ee = es + int(round(WINDOW_SEC * EEG_FS))
    fs_ = int(round(fnirs_start_sec * FNIRS_FS)); fe = fs_ + int(round(WINDOW_SEC * FNIRS_FS))
    bs = fs_ - int(round(FNIRS_BASELINE_SEC * FNIRS_FS))
    if es < 0 or ee > eeg_cms.shape[0] or bs < 0 or fe > fnirs_pfc.shape[0]:
        return None
    e_vals = eeg_features(eeg_cms[es:ee], EEG_FS)
    seg = fnirs_pfc[fs_:fe] - fnirs_pfc[bs:fs_].mean(axis=0, keepdims=True)
    f_vals = fnirs_features(seg, FNIRS_FS)
    return np.concatenate([e_vals, f_vals]).astype(np.float64)


def extract_block_windows(eeg_cms, fnirs_pfc, blocks, subject_id):
    """Block-locked windows.

    `blocks` is a list of dicts: {eeg_onset_sec, fnirs_onset_sec, length_sec, label (or None), block_id, extra...}.
    Returns (rows, skipped): rows are dicts with metadata + feature values.
    """
    cols = cms_columns()
    rows, skipped = [], 0
    for b in blocks:
        n = windows_per_block(b["length_sec"])
        for k in range(n):
            off = k * STRIDE_SEC
            vals = window_features(eeg_cms, fnirs_pfc, b["eeg_onset_sec"] + off, b["fnirs_onset_sec"] + off)
            if vals is None:
                skipped += 1
                continue
            row = {"subject_id": subject_id, "trial_id": f"{subject_id}_{b['block_id']}",
                   "window_id": k, "window_start_sec": float(b["eeg_onset_sec"] + off)}
            if b.get("label") is not None:
                row["Cognitive_Load"] = int(b["label"])
            for key, v in b.items():
                if key.startswith("label_"):
                    row[key] = v
            row.update(zip(cols, vals))
            rows.append(row)
    return rows, skipped


def extract_continuous_windows(eeg_cms, fnirs_pfc, subject_id, fnirs_offset_sec=0.0, max_windows=None):
    """Windows over a whole recording (no events). The first window starts after the fNIRS baseline period."""
    dur = min(eeg_cms.shape[0] / EEG_FS, (fnirs_pfc.shape[0] / FNIRS_FS) - fnirs_offset_sec)
    block = {"eeg_onset_sec": FNIRS_BASELINE_SEC, "fnirs_onset_sec": FNIRS_BASELINE_SEC + fnirs_offset_sec,
             "length_sec": dur - FNIRS_BASELINE_SEC, "label": None, "block_id": "cont"}
    rows, skipped = extract_block_windows(eeg_cms, fnirs_pfc, [block], subject_id)
    return rows[:max_windows] if max_windows else rows, skipped


# ── Event helpers ───────────────────────────────────────────────────────────

def decode_sync_block_onsets(sync, fs, block_sec, tol_sec=2.0):
    """Block onsets (seconds, fNIRS clock) from an analog sync trace.

    The trace rises at every block start and block end. Rising edges are found at
    half the trace's range; a start is an edge followed by another edge
    `block_sec` (± tol) later. Returns the list of starts.
    """
    s = np.nan_to_num(np.asarray(sync, dtype=np.float64).ravel())
    if s.size == 0 or np.ptp(s) <= 0:
        return []
    hi = s > (s.min() + s.max()) / 2.0
    edges = (np.flatnonzero(np.diff(hi.astype(np.int8)) == 1) + 1) / float(fs)
    starts, i = [], 0
    while i < len(edges) - 1:
        if abs((edges[i + 1] - edges[i]) - block_sec) <= tol_sec:
            starts.append(float(edges[i])); i += 2
        else:
            i += 1
    return starts


def event_blocks(events, gap_sec=10.0):
    """Group consecutive same-type events into blocks: [(type, first_latency_sec, last_latency_sec, n)]."""
    ev = sorted(events, key=lambda e: float(e["latency_sec"]))
    blocks = []
    for e in ev:
        t, typ = float(e["latency_sec"]), str(e["type"]).strip()
        if blocks and blocks[-1][0] == typ and t - blocks[-1][2] < gap_sec:
            b = blocks[-1]; blocks[-1] = (typ, b[1], t, b[3] + 1)
        else:
            blocks.append((typ, t, t, 1))
    return blocks


def align_event_and_sync_blocks(events, sync, fnirs_fs, block_sec, sync_block_sec, code_label,
                                n_blocks=None, min_events=8, max_gap_mismatch_sec=1.0):
    """Block-locked onsets on both clocks: EEG from event blocks, fNIRS from the sync trace.

    The two sequences are accepted only if they have the same number of blocks and the
    spacing between consecutive blocks agrees within `max_gap_mismatch_sec` on both
    clocks (an independent check that the decoding is right). Labels come from
    `code_label` (event code -> class); unknown codes are an error.

    Returns (blocks, info). Raises CMSError when alignment cannot be established.
    """
    eb = [b for b in event_blocks(events) if b[3] >= min_events]
    onsets = decode_sync_block_onsets(sync, fnirs_fs, sync_block_sec) if sync is not None else []
    info = {"eeg_blocks": [(b[0], round(b[1], 3), b[3]) for b in eb],
            "fnirs_sync_onsets": [round(x, 3) for x in onsets]}
    if not eb:
        raise CMSError("No task blocks were found in the EEG events.", info)
    if n_blocks is not None and len(eb) != n_blocks:
        raise CMSError(f"Expected {n_blocks} EEG event blocks, found {len(eb)}.", info)
    if len(onsets) != len(eb):
        raise CMSError(f"The fNIRS sync trace decoded {len(onsets)} block onsets; the EEG has {len(eb)} blocks.",
                       info)
    if len(eb) > 1:
        mismatch = float(np.max(np.abs(np.diff([b[1] for b in eb]) - np.diff(onsets))))
    else:
        mismatch = 0.0
    info["fnirs_minus_eeg_sec"] = [round(f - b[1], 3) for f, b in zip(onsets, eb)]
    info["max_gap_mismatch_sec"] = round(mismatch, 3)
    if mismatch > max_gap_mismatch_sec:
        raise CMSError(f"EEG and fNIRS block spacing disagree by {mismatch:.2f} s.", info)
    blocks = []
    for k, (b, f) in enumerate(zip(eb, onsets)):
        if b[0] not in code_label:
            raise CMSError(f"Unknown event code {b[0]!r}.", info)
        blocks.append({"eeg_onset_sec": b[1], "fnirs_onset_sec": f, "length_sec": block_sec,
                       "label": code_label[b[0]], "block_id": f"b{k}_code{b[0]}", "event_code": int(b[0])})
    return blocks, info
