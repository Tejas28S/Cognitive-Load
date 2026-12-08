"""
build_cms_features.py: raw TU Berlin and raw Stroop recordings -> Common Montage Space feature tables.

    python cross_dataset/build_cms_features.py                # both datasets
    python cross_dataset/build_cms_features.py --only stroop

Outputs (outputs/cross_dataset/):
    tub_cms.csv      TU Berlin n-back, 0-back (Low, 0) vs 3-back (High, 1), 26 subjects
    stroop_cms.csv   Stroop, neutral (Low, 0) vs incongruent (High, 1), 21 subjects
    build_log.json   per-subject alignment details, exclusions, row counts

All features come from ingestion/common_space.py, the same code the website uses.

Alignment
- TU Berlin: the EEG and NIRS files are on DIFFERENT clocks (e.g. VP001: first session marker at 30.0 s in the
  EEG file and 46.56 s in the NIRS file). Each modality is therefore cut at its OWN session markers, and the two
  marker sequences are checked to carry the same condition order.
- Stroop: EEG block onsets are the first stimulus event of each block (EEGLAB events); fNIRS block onsets are
  decoded from the analog sync trace (rising edges at block start and end, 32.4 s apart).

Task blocks: TU Berlin 40 s (20 stimuli x 2 s after the session marker); Stroop 32 s (16 stimuli x 2 s).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))

from ingestion import common_space as cms                              # noqa: E402

OUT = os.path.join(ROOT, "outputs", "cross_dataset")
TUB_EEG = os.path.join(ROOT, "data", "EEG_01-26_MATLAB")
TUB_NIRS = os.path.join(ROOT, "data", "NIRS_01-26_MATLAB")
STROOP_EEG = os.path.join(ROOT, "data", "stroop_raw", "eeg_mat", "Raw EEG Data In mat")
STROOP_FNIRS = os.path.join(ROOT, "data", "stroop_raw", "fnirs_mat", "Raw fNIRS Data In mat")

TUB_BLOCK_SEC = 40.0
STROOP_BLOCK_SEC = 32.0
STROOP_SYNC_BLOCK_SEC = 32.4
STROOP_CODE_LABEL = {"1": 0, "2": 1}          # primary: event code 1 = neutral (Low), 2 = incongruent (High)
STROOP_DOC_ORDER = [0, 0, 1, 1]               # sensitivity: N, N, I, I as written in the dataset description


# ── TU Berlin ───────────────────────────────────────────────────────────────

def _sessions(mrk_path):
    m = sio.loadmat(mrk_path)["mrk_nback"][0, 0]
    names = [str(c[0]) for c in m["className"].ravel()]
    t = m["time"].ravel() / 1000.0
    y = m["y"].argmax(axis=0)
    out = []
    for ti, yi in zip(t, y):
        n = names[yi]
        if n.endswith("session"):
            out.append((float(ti), n.split("-")[0]))     # ("0" | "2" | "3")
    return out


def tub_subject(vp):
    eeg_dir = os.path.join(TUB_EEG, f"{vp}-EEG")
    nirs_dir = os.path.join(TUB_NIRS, f"{vp}-NIRS")
    e = sio.loadmat(os.path.join(eeg_dir, "cnt_nback.mat"))["cnt_nback"][0, 0]
    eeg = e["x"].astype(np.float64)
    eeg_fs = float(e["fs"].flat[0])
    eeg_names = [str(c[0]) for c in e["clab"].ravel()]
    n = sio.loadmat(os.path.join(nirs_dir, "cnt_nback.mat"))["cnt_nback"][0, 0]
    oxy, deoxy = n["oxy"][0, 0], n["deoxy"][0, 0]
    hbo, hbr = oxy["x"].astype(np.float64), deoxy["x"].astype(np.float64)
    nirs_fs = float(oxy["fs"].flat[0])
    nirs_names = [str(c[0]) for c in oxy["clab"].ravel()]

    s_eeg = _sessions(os.path.join(eeg_dir, "mrk_nback.mat"))
    s_nirs = _sessions(os.path.join(nirs_dir, "mrk_nback.mat"))
    if [c for _, c in s_eeg] != [c for _, c in s_nirs]:
        raise RuntimeError(f"{vp}: EEG and NIRS session sequences differ")

    e_cms, f_pfc = cms.prepare_signals(eeg, eeg_names, eeg_fs, hbo, hbr, nirs_fs,
                                       fnirs_channels=nirs_names, prefrontal_rule="prefix")
    blocks = []
    for i, ((te, c), (tn, _)) in enumerate(zip(s_eeg, s_nirs)):
        if c not in ("0", "3"):
            continue
        blocks.append({"eeg_onset_sec": te, "fnirs_onset_sec": tn, "length_sec": TUB_BLOCK_SEC,
                       "label": 0 if c == "0" else 1, "block_id": f"s{i:02d}_{c}back"})
    rows, skipped = cms.extract_block_windows(e_cms, f_pfc, blocks, vp)
    offsets = [tn - te for (te, _), (tn, _) in zip(s_eeg, s_nirs)]
    log = {"subject": vp, "n_blocks": len(blocks), "rows": len(rows), "skipped_windows": skipped,
           "n_prefrontal_nirs": len(cms.prefrontal_indices(nirs_names, "prefix")),
           "nirs_minus_eeg_clock_sec": {"first": round(offsets[0], 3), "min": round(min(offsets), 3),
                                        "max": round(max(offsets), 3)}}
    return rows, log


# ── Stroop ──────────────────────────────────────────────────────────────────

def _stroop_parser():
    from ingestion.canonical import AliasIndex, load_canonical_schema, load_dataset_profiles
    from ingestion.normalizer import SchemaNormalizer
    from ingestion.parser import DatasetParser
    aliases = AliasIndex()
    return DatasetParser(load_dataset_profiles(), aliases), SchemaNormalizer(aliases, load_canonical_schema())


def stroop_blocks(events, sync, fnirs_fs):
    """EEG event blocks paired with sync-decoded fNIRS onsets (common_space.align_event_and_sync_blocks)."""
    blocks, info = cms.align_event_and_sync_blocks(events, sync, fnirs_fs, STROOP_BLOCK_SEC, STROOP_SYNC_BLOCK_SEC,
                                                   STROOP_CODE_LABEL, n_blocks=4)
    for k, b in enumerate(blocks):
        b["label_doc_order"] = STROOP_DOC_ORDER[k]
    return blocks, info


def stroop_subject(sid):
    warnings.filterwarnings("ignore")
    parser, normalizer = _stroop_parser()
    pe = parser.parse(path=os.path.join(STROOP_EEG, f"{sid}.mat"), filename=f"{sid}.mat", dataset="stroop")
    pf = parser.parse(path=os.path.join(STROOP_FNIRS, f"{sid}.mat"), filename=f"{sid}.mat", dataset="stroop")
    re_, _ = normalizer.normalize_recording(pe.recording)
    rf = pf.recording
    log = {"subject": sid}
    try:
        blocks, info = stroop_blocks(re_.events, rf.fnirs_sync, rf.fnirs_fs)
    except Exception as exc:                                  # logged and excluded, never guessed
        log.update({"excluded": True, "reason": str(exc)})
        return [], log
    log.update(info)
    e_cms, f_pfc = cms.prepare_signals(re_.eeg, re_.eeg_channels, re_.eeg_fs, rf.hbo, rf.hbr, rf.fnirs_fs,
                                       prefrontal_rule="all")
    rows, skipped = cms.extract_block_windows(e_cms, f_pfc, blocks, sid)
    by_block = {b["block_id"]: b for b in blocks}
    for r in rows:                                            # label_doc_order is copied by extract_block_windows
        r["event_code"] = by_block[r["trial_id"].split("_", 1)[1]]["event_code"]
    log.update({"rows": len(rows), "skipped_windows": skipped, "excluded": False,
                "code_sequence": [b["event_code"] for b in blocks]})
    return rows, log


# ── Main ────────────────────────────────────────────────────────────────────

def _write(rows, path, extra_meta):
    meta = ["subject_id", "trial_id", "window_id", "window_start_sec", "Cognitive_Load"] + extra_meta
    df = pd.DataFrame(rows)
    df = df[meta + cms.cms_columns()]
    df.to_csv(path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["tub", "stroop"])
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "build_log.json")
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    log["cms"] = {"version": cms.CMS_VERSION, "eeg_channels": cms.CMS_EEG_CHANNELS,
                  "window_sec": cms.WINDOW_SEC, "stride_sec": cms.STRIDE_SEC,
                  "fnirs_baseline_sec": cms.FNIRS_BASELINE_SEC, "n_features": len(cms.cms_columns())}

    if args.only in (None, "tub"):
        t0 = time.time()
        vps = sorted(os.path.basename(p)[:5] for p in glob.glob(os.path.join(TUB_NIRS, "VP*-NIRS")))
        res = Parallel(n_jobs=args.jobs)(delayed(tub_subject)(vp) for vp in vps)
        rows = [r for rr, _ in res for r in rr]
        df = _write(rows, os.path.join(OUT, "tub_cms.csv"), [])
        log["tu_berlin"] = {"subjects": [l for _, l in res], "n_rows": len(df), "n_subjects": df.subject_id.nunique(),
                            "class_counts": df.Cognitive_Load.value_counts().sort_index().to_dict(),
                            "n_nan": int(df[cms.cms_columns()].isna().sum().sum()),
                            "block_sec": TUB_BLOCK_SEC, "seconds": round(time.time() - t0, 1)}
        print("TU Berlin:", len(df), "rows,", df.subject_id.nunique(), "subjects", log["tu_berlin"]["class_counts"])

    if args.only in (None, "stroop"):
        t0 = time.time()
        sids = sorted((os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(STROOP_EEG, "S*.mat"))),
                      key=lambda s: int(s[1:]))
        res = Parallel(n_jobs=args.jobs)(delayed(stroop_subject)(s) for s in sids)
        rows = [r for rr, _ in res for r in rr]
        df = _write(rows, os.path.join(OUT, "stroop_cms.csv"), ["label_doc_order", "event_code"])
        logs = [l for _, l in res]
        log["stroop"] = {"subjects": logs, "n_rows": len(df), "n_subjects": df.subject_id.nunique(),
                         "excluded": [l["subject"] for l in logs if l.get("excluded")],
                         "class_counts": df.Cognitive_Load.value_counts().sort_index().to_dict(),
                         "n_nan": int(df[cms.cms_columns()].isna().sum().sum()),
                         "labels": {"primary": "event code 1 = neutral (Low, 0), 2 = incongruent (High, 1)",
                                    "sensitivity": "label_doc_order: blocks N, N, I, I per the dataset description"},
                         "block_sec": STROOP_BLOCK_SEC, "seconds": round(time.time() - t0, 1)}
        print("Stroop:", len(df), "rows,", df.subject_id.nunique(), "subjects; excluded:", log["stroop"]["excluded"])

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, default=str)


if __name__ == "__main__":
    main()
