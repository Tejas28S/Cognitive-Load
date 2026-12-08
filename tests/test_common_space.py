"""Tests for the Common Montage Space (ingestion/common_space.py) and its serving path."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "backend"))

from ingestion import common_space as cms   # noqa: E402

RNG = np.random.default_rng(0)


def test_column_names_and_counts():
    cols = cms.cms_columns()
    assert len(cms.cms_eeg_columns()) == 14 * 18 == 252
    assert len(cms.cms_fnirs_columns()) == 26
    assert len(cols) == len(set(cols)) == 278
    assert cols[0] == "eeg_Fp1_delta_mean"
    assert cols[251] == "eeg_O2_engage_slope"
    assert cols[252] == "hbo_PFC_mean" and cols[-1] == "hbr_PFC_auc"


def test_car_reference_and_order():
    names = ["VEOG"] + list(reversed(cms.CMS_EEG_CHANNELS)) + ["Fz"]
    x = RNG.normal(size=(500, len(names))) + 7.0
    out = cms.select_and_reference_eeg(x, [n.upper() for n in names])
    assert out.shape == (500, 14)
    np.testing.assert_allclose(out.mean(axis=1), 0, atol=1e-10)
    # Column 0 must be Fp1 (last of the reversed block), re-referenced.
    fp1 = x[:, names.index("Fp1")]
    sel = x[:, [names.index(c) for c in cms.CMS_EEG_CHANNELS]]
    np.testing.assert_allclose(out[:, 0], fp1 - sel.mean(axis=1))


def test_missing_electrode_refuses():
    names = [c for c in cms.CMS_EEG_CHANNELS if c != "Pz"]
    with pytest.raises(cms.CMSError) as e:
        cms.select_and_reference_eeg(np.zeros((10, 13)), names)
    assert e.value.detail["missing_eeg_electrodes"] == ["Pz"]


def test_prefrontal_rules():
    names = ["AF7", "FCC3", "AFp3", "PO1", "AFF5"]
    assert cms.prefrontal_indices(names, "prefix") == [0, 2, 4]
    assert cms.prefrontal_indices(names, ["po1", "AF7"]) == [0, 3]
    assert cms.prefrontal_indices(names, "all") == [0, 1, 2, 3, 4]
    with pytest.raises(cms.CMSError):
        cms.prefrontal_indices(["C3", "C4"], "prefix")


def test_window_features_baseline_rule():
    eeg = RNG.normal(size=(int(40 * cms.EEG_FS), 14))
    f = np.zeros((int(40 * cms.FNIRS_FS), 2))
    f[:, 0] = 5.0                       # a constant offset must vanish after baseline subtraction
    f[int(20 * cms.FNIRS_FS):, 1] = 1.0  # a step at 20 s
    v = cms.window_features(eeg, f, 20.0, 20.0)
    assert v.shape == (278,)
    hbo_mean, hbr_mean = v[252], v[252 + 13]
    assert abs(hbo_mean) < 1e-9
    assert abs(hbr_mean - 1.0) < 1e-9
    # Windows that need data before t=0 (baseline) or past the end are skipped.
    assert cms.window_features(eeg, f, 2.0, 2.0) is None
    assert cms.window_features(eeg, f, 35.0, 35.0) is None


def test_windows_per_block():
    assert cms.windows_per_block(60) == 11
    assert cms.windows_per_block(32) == 5
    assert cms.windows_per_block(9) == 0


def test_block_extraction_rows():
    eeg = RNG.normal(size=(int(100 * cms.EEG_FS), 14))
    f = RNG.normal(size=(int(100 * cms.FNIRS_FS), 2))
    blocks = [{"eeg_onset_sec": 10, "fnirs_onset_sec": 12, "length_sec": 32, "label": 1,
               "block_id": "b0", "label_doc_order": 0}]
    rows, skipped = cms.extract_block_windows(eeg, f, blocks, "S9")
    assert skipped == 0 and len(rows) == 5
    assert rows[0]["Cognitive_Load"] == 1 and rows[0]["label_doc_order"] == 0
    assert rows[4]["window_start_sec"] == 30.0
    assert all(k in rows[0] for k in cms.cms_columns())


def test_sync_decoder():
    fs = 100.0
    sync = np.zeros(int(300 * fs))
    for t in (27.3, 59.7, 83.5, 115.9, 139.6, 172.0, 195.7, 228.1, 233.9):
        i = int(t * fs)
        sync[i:i + 20] = 3.0
    starts = cms.decode_sync_block_onsets(sync, fs, block_sec=32.4)
    np.testing.assert_allclose(starts, [27.3, 83.5, 139.6, 195.7], atol=0.02)
    assert cms.decode_sync_block_onsets(np.zeros(100), fs, 32.4) == []


def test_event_blocks():
    ev = [{"type": t, "latency_sec": s} for t, s in
          [(1, 0), (1, 2), (1, 4), (2, 40), (2, 42), (1, 80)]]
    b = cms.event_blocks(ev)
    assert [(x[0], x[3]) for x in b] == [("1", 3), ("2", 2), ("1", 1)]


def test_prepare_signals_shapes():
    names = cms.CMS_EEG_CHANNELS + ["HEOG"]
    eeg = RNG.normal(size=(30_000, 15))          # 30 s at 1000 Hz
    hbo = RNG.normal(size=(3_000, 20))           # 30 s at 100 Hz
    e, f = cms.prepare_signals(eeg, names, 1000, hbo, hbo * 0.5, 100)
    assert e.shape == (6_000, 14) and f.shape == (300, 2)


def test_align_event_and_sync_blocks():
    fs = 100.0
    sync = np.zeros(int(300 * fs))
    onsets_f = [27.3, 83.4, 139.5, 195.6]
    for t in onsets_f:
        for e in (t, t + 32.4):
            sync[int(e * fs):int(e * fs) + 20] = 2.5
    events = [{"type": str(c), "latency_sec": t0 + 5.1 + 2 * k}
              for t0, c in zip(onsets_f, (1, 2, 1, 2)) for k in range(16)]
    blocks, info = cms.align_event_and_sync_blocks(events, sync, fs, 32.0, 32.4, {"1": 0, "2": 1}, n_blocks=4)
    assert [b["label"] for b in blocks] == [0, 1, 0, 1]
    assert info["max_gap_mismatch_sec"] < 0.05
    # A sync trace whose spacing disagrees with the EEG blocks must be rejected, not used.
    bad = np.zeros_like(sync)
    for t in (10.0, 80.0, 150.0, 220.0):
        for e in (t, t + 32.4):
            bad[int(e * fs):int(e * fs) + 20] = 2.5
    with pytest.raises(cms.CMSError):
        cms.align_event_and_sync_blocks(events, bad, fs, 32.0, 32.4, {"1": 0, "2": 1}, n_blocks=4)


# ── Serving bundle + pipeline (skipped until serving_common/ is exported) ──

BUNDLE = os.path.join(ROOT, "serving_common")
HAS_BUNDLE = os.path.isfile(os.path.join(BUNDLE, "model_weights.pt"))
STROOP_EEG = os.path.join(ROOT, "data", "stroop_raw", "eeg_mat", "Raw EEG Data In mat", "S1.mat")
STROOP_FNIRS = os.path.join(ROOT, "data", "stroop_raw", "fnirs_mat", "Raw fNIRS Data In mat", "S1.mat")
HAS_STROOP = os.path.isfile(STROOP_EEG) and os.path.isfile(STROOP_FNIRS)
needs_bundle = pytest.mark.skipif(not HAS_BUNDLE, reason="serving_common/ not exported")


@needs_bundle
def test_bundle_loads_with_existing_services():
    from model_service import ModelService
    from upload_service import UploadService
    ms, us = ModelService(serving_dir=BUNDLE), UploadService(serving_dir=BUNDLE)
    assert us.eeg_cols == cms.cms_eeg_columns() and us.fnirs_cols == cms.cms_fnirs_columns()
    assert ms.n_eeg == 252 and us.schema["cms"]["version"] == cms.CMS_VERSION
    import pandas as pd
    df = pd.read_csv(os.path.join(BUNDLE, "upload_template.csv"))
    x, *_ = us.preprocess(df)
    out = ms.predict_batch(x.tolist())
    assert len(out) == len(df) and set(out[0]["probabilities"]) == {"Low", "High"}


@needs_bundle
def test_cms_path_refuses_missing_electrode():
    from ingestion.canonical import CanonicalRecording
    from ingestion.normalizer import MappingReport
    from ingestion.parser import ParseResult
    from ingestion.pipeline import UniversalPredictor
    p = UniversalPredictor(version="common")
    names = [c for c in cms.CMS_EEG_CHANNELS if c != "Oz" and c != "O2"]
    rec = CanonicalRecording(eeg=RNG.normal(size=(20_000, len(names))), eeg_channels=names, eeg_fs=200.0,
                             hbo=RNG.normal(size=(1_000, 4)), hbr=RNG.normal(size=(1_000, 4)), fnirs_fs=10.0)
    out = p._predict_cms(rec, MappingReport(), {}, [ParseResult(kind="signals", recording=rec)], "X", None)
    assert out["refused"] and out["error_code"] == "insufficient_channel_coverage"
    assert out["detail"]["missing_eeg_electrodes"] == ["O2"]


@needs_bundle
@pytest.mark.skipif(not HAS_STROOP, reason="Stroop raw data not downloaded")
def test_stroop_s1_end_to_end_matches_offline_table():
    import pandas as pd
    from ingestion.pipeline import UniversalPredictor
    p = UniversalPredictor(version="common")
    out = p.predict([{"path": STROOP_EEG, "filename": "S1.mat"}, {"path": STROOP_FNIRS, "filename": "S1.mat"}],
                    dataset="stroop", subject_id="S1")
    assert out["ok"] and out["feature_space"]["windowing"] == "block_locked"
    assert out["feature_space"]["alignment"]["status"] == "validated"
    assert out["n_rows"] == 20 and out["accuracy_vs_uploaded_labels"] is not None
    # The website path and the offline evaluation table compute the same features.
    table = os.path.join(ROOT, "outputs", "cross_dataset", "stroop_cms.csv")
    if os.path.isfile(table):
        off = pd.read_csv(table)
        off = off[off.subject_id == "S1"]
        assert len(off) == 20
        assert [r["true_label"] for r in out["predictions"]] == off["Cognitive_Load"].tolist()


@needs_bundle
@pytest.mark.skipif(not HAS_STROOP, reason="Stroop raw data not downloaded")
def test_api_auto_routes_stroop_to_common_model():
    try:
        from fastapi.testclient import TestClient
        import main
        c = TestClient(main.app)
    except RuntimeError as exc:                       # starlette's TestClient needs httpx2
        pytest.skip(f"TestClient unavailable: {exc}")
    with open(STROOP_EEG, "rb") as fe, open(STROOP_FNIRS, "rb") as ff:
        files = [("files", ("S1.mat", fe.read())), ("files", ("S1.mat", ff.read()))]
    r = c.post("/api/predict/universal", params={"version": "auto", "dataset": "stroop"}, files=files)
    assert r.status_code == 200, r.text[:500]
    body = r.json()
    assert body["model_used"] == "common"
    assert [s["outcome"] for s in body["routing"]] == ["refused", "answered"]
    assert body["full_montage_refusal"]["error_code"] == "insufficient_channel_coverage"
